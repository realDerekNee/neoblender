// Temporary PR 72 instrument. Linked only to the two review builds.
// Validate the default device and bound each completed Metal command,
// including commands used by the denoiser in the same worker.
#include <math.h>

enum verdict { OK, SLOW, STOP };
enum { HARD_MS = 250 };

static enum verdict classify(int completed, double start, double end, unsigned audit) {
    if (!completed || !isfinite(start) || !isfinite(end) || start <= 0 || end <= start)
        return STOP;
    double ms = 1e3 * (end - start);
    // A caller may explicitly request a tighter historical stop, never a higher one.
    if (ms >= HARD_MS || (audit < 100 && ms >= audit)) return STOP;
    return ms >= audit ? SLOW : OK;
}

static int delay_ms(unsigned n) {
    if (n >= 8) return -1;
    if (n < 3) return 0;
    return n == 7 ? 250 : 16 << (n - 3);
}

#ifndef NB_REVIEW_HOST_TEST
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/runtime.h>
#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <time.h>

static IMP previous;
static _Atomic(unsigned long long) peak, submitted, completed;
static _Atomic(unsigned long long) slow, resume_ns;
static _Atomic(unsigned) streak;
static unsigned limit_ms = 100;

static void record(id<MTLCommandBuffer> buffer, SEL selector) {
    // The rendering thread may already have yielded. Wait only for the
    // remainder and never sleep in a Metal completion callback.
    for (;;) {
        unsigned long long target = atomic_load(&resume_ns);
        if (!target) break;
        unsigned long long now = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        if (now >= target) break;
        usleep((useconds_t)((target-now+999)/1000));
    }
    unsigned long long serial = atomic_fetch_add(&submitted, 1) + 1;
    [buffer addCompletedHandler:^(id<MTLCommandBuffer> finished) {
        double start = finished.GPUStartTime, end = finished.GPUEndTime;
        double duration = 1e3 * (end - start);
        enum verdict action = classify(finished.status == MTLCommandBufferStatusCompleted,
                                       start, end, limit_ms);
        if (duration >= 10 || serial <= 5 || action != OK)
            fprintf(stderr, "NB_REVIEW_STAGE i=%llu label=%s ms=%.6f\n",serial,finished.label.UTF8String ?: "(private)", duration);
        if (duration >= 10 || serial <= 5 || action != OK)
            fprintf(stderr, "NB_REVIEW_CLOCK pid=%d i=%llu start=%.9f end=%.9f completed_ns=%llu\n",
                    getpid(), serial, finished.GPUStartTime, finished.GPUEndTime, clock_gettime_nsec_np(CLOCK_UPTIME_RAW));
        if (action == STOP) {
            fprintf(stderr, "NB_REVIEW_LIMIT ms=%.6f status=%ld\n", duration, (long)finished.status);
            _exit(91);
        }
        if (action == SLOW) {
            atomic_fetch_add(&slow, 1);
            fprintf(stderr, "NB_REVIEW_SLOW i=%llu ms=%.6f\n", serial, duration);
            int delay = delay_ms(atomic_fetch_add(&streak, 1) + 1);
            if (delay < 0) {
                fprintf(stderr, "NB_REVIEW_BUSY GPU is busy. Close other GPU-intensive apps and try again.\n");
                _exit(96);
            }
            if (delay) atomic_store(&resume_ns, clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
                                               + (unsigned long long)delay * 1000000);
        } else {
            atomic_store(&streak, 0);
        }
        unsigned long long ns = llround(duration * 1e6);
        unsigned long long old = atomic_load(&peak);
        while (ns > old && !atomic_compare_exchange_weak(&peak, &old, ns)) {}
        atomic_fetch_add(&completed, 1);
    }];
    ((void (*)(id, SEL))previous)(buffer, selector);
}

static void report(void) {
    for (int i = 0; i < 500 && atomic_load(&submitted) != atomic_load(&completed); ++i)
        usleep(1000);
    fprintf(stderr, "NB_REVIEW_COMMANDS count=%llu peak_ms=%.6f submitted=%llu\n",
            atomic_load(&completed), atomic_load(&peak) / 1e6, atomic_load(&submitted));
    fprintf(stderr, "NB_REVIEW_AUDIT slow=%llu\n", atomic_load(&slow));
    if (atomic_load(&submitted) != atomic_load(&completed)) _exit(92);
}

__attribute__((constructor)) static void install_guard(void) {
    @autoreleasepool {
        setenv("NB_BENCH_STOP_ON_RESET", "1", 1);
        setenv("NB_CORE_PACED", "1", 1);
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        const char *str = getenv("NB_REVIEW_GUARD_MS");
        if (str && atoi(str) > 0 && atoi(str) < 100) limit_ms = (unsigned)atoi(str);
        if (!device || !device.supportsRaytracing) {
            fprintf(stderr, "NB_REVIEW_DEVICE rt=0\n");
            _exit(93);
        }
        id<MTLCommandQueue> queue = [device newCommandQueue];
        id<MTLCommandBuffer> example = [queue commandBuffer];
        if (!example) _exit(94);
        Class cls = object_getClass(example);
        Method m = class_getInstanceMethod(cls, @selector(commit));
        if (!m) _exit(95);
        previous = method_getImplementation(m);
        class_replaceMethod(cls, @selector(commit), (IMP)record, method_getTypeEncoding(m));
        atexit(report);
        fprintf(stderr, "NB_REVIEW_DEVICE rt=1 limit_ms=%u name=%s registry=%llu\n",
                limit_ms, device.name.UTF8String, (unsigned long long)device.registryID);
        fprintf(stderr, "NB_REVIEW_POLICY audit_ms=%u hard_ms=%d\n", limit_ms,
                limit_ms < 100 ? (int)limit_ms : HARD_MS);
    }
}
#endif
