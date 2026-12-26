// R26 benchmark only. Observe physical Metal submissions in the synchronous
// OIDN call window of one Neo worker. No queue creation, dispatches or fences.
// This file is not linked into a normal product build.
#import <Metal/Metal.h>
#import <objc/runtime.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

typedef struct {
    unsigned call, count, pending, peak_index;
    unsigned long long peak_ns;
    bool closed, invalid;
} Window;

// Shared by OIDN's host threads. Only the concrete command-buffer class used
// by the renderer is observed. No process injection or change to Blender.
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static _Atomic(bool) enabled;
static IMP original;
static Window *current;
static unsigned calls;

// Caller holds lock. The last completion may be delivered after readback.
// In that case finish in the callback, without waiting inside a frame timer.
static void publish(Window *w) {
    if (!w->closed || w->pending) return;
    fprintf(stderr, "NB_OIDN_COMMANDS {\"pid\":%d,\"call\":%u,\"count\":%u,"
                    "\"max_ns\":%llu,\"command\":%u,\"valid\":%s}\n",
            getpid(), w->call, w->count, w->peak_ns, w->peak_index,
            (!w->invalid && w->count && w->peak_ns) ? "true" : "false");
    free(w);
}

static void record_commit(id<MTLCommandBuffer> buffer, SEL selector) {
    if (atomic_load_explicit(&enabled, memory_order_acquire)) {
        pthread_mutex_lock(&lock);
        Window *w = current;
        unsigned index = 0;
        if (w) {
            ++w->pending;
            index = ++w->count;
        }
        pthread_mutex_unlock(&lock);
        if (w) {
            [buffer addCompletedHandler:^(id<MTLCommandBuffer> cb) {
                double a = cb.GPUStartTime, b = cb.GPUEndTime;
                bool ok = cb.status == MTLCommandBufferStatusCompleted &&
                          isfinite(a) && isfinite(b) && a > 0 && b > a;
                unsigned long long ns = ok ? llround((b - a) * 1.e9) : 0;
                pthread_mutex_lock(&lock);
                if (!ns) w->invalid = true;
                if (ns > w->peak_ns) {
                    w->peak_ns = ns;
                    w->peak_index = index;
                }
                // Preserve the violation even if a later command never finishes.
                if (ns >= 100000000ULL)
                    fprintf(stderr, "NB_OIDN_LIMIT {\"pid\":%d,\"call\":%u,"
                                    "\"command\":%u,\"ns\":%llu}\n",
                            getpid(), w->call, index, ns);
                --w->pending;
                publish(w);
                pthread_mutex_unlock(&lock);
            }];
        }
    }
    ((void (*)(id, SEL))original)(buffer, selector);
}

// Called once, before the measured OIDN calls, with a live tracing buffer.
// class_replaceMethod targets the concrete class even for an inherited method.
void nb_oidn_watch_buffer(void *example) {
    Class cls = object_getClass((__bridge id)example);
    Method method = class_getInstanceMethod(cls, @selector(commit));
    if (!method || original) return;
    original = method_getImplementation(method);
    class_replaceMethod(cls, @selector(commit), (IMP)record_commit, method_getTypeEncoding(method));
}

void *nb_oidn_window_begin(void) {
    Window *w = calloc(1, sizeof(*w));
    if (!w) return NULL;
    pthread_mutex_lock(&lock);
    w->call = ++calls;
    if (!original || current) {
        w->invalid = true;
        if (current) current->invalid = true;
    } else {
        current = w;
        atomic_store_explicit(&enabled, true, memory_order_release);
    }
    pthread_mutex_unlock(&lock);
    return w;
}

void nb_oidn_window_end(void *handle) {
    Window *w = handle;
    if (!w) return;
    pthread_mutex_lock(&lock);
    if (w == current) {
        atomic_store_explicit(&enabled, false, memory_order_release);
        current = NULL;
    }
    w->closed = true;
    publish(w);
    pthread_mutex_unlock(&lock);
}
