// Temporary PR 72 instrument. Linked only to the two review builds.
// Validate the default device and bound each completed Metal command,
// including commands used by the denoiser in the same worker.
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
static unsigned limit_ms = 100;

static void record(id<MTLCommandBuffer> buffer, SEL selector) {
    unsigned long long serial = atomic_fetch_add(&submitted, 1) + 1;
    [buffer addCompletedHandler:^(id<MTLCommandBuffer> finished) {
        double duration = 1e3 * (finished.GPUEndTime - finished.GPUStartTime);
        if (duration >= 10 || serial <= 5 || finished.status != MTLCommandBufferStatusCompleted)
            fprintf(stderr, "NB_REVIEW_STAGE i=%llu label=%s ms=%.6f\n",serial,finished.label.UTF8String ?: "(private)", duration);
        if (duration >= 10 || serial <= 5 || finished.status != MTLCommandBufferStatusCompleted)
            fprintf(stderr, "NB_REVIEW_CLOCK pid=%d i=%llu start=%.9f end=%.9f completed_ns=%llu\n",
                    getpid(), serial, finished.GPUStartTime, finished.GPUEndTime, clock_gettime_nsec_np(CLOCK_UPTIME_RAW));
        if (finished.status != MTLCommandBufferStatusCompleted ||
            !isfinite(duration) || duration <= 0 || duration >= limit_ms) {
            fprintf(stderr, "NB_REVIEW_LIMIT ms=%.6f status=%ld\n", duration, (long)finished.status);
            _exit(91);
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
    }
}
