// Local, opt-in Blender benchmark probe. Observe only command buffers that open
// an acceleration-structure encoder. No change to commands, waits or resources.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/runtime.h>
#import <stdatomic.h>
#import <unistd.h>

static id<MTLDevice> device;
static IMP original;
static atomic_ulong high;
static atomic_bool done;
static atomic_int pending;

static void sample(void) {
    unsigned long n = device.currentAllocatedSize;
    unsigned long last = atomic_load(&high);
    while (n > last && !atomic_compare_exchange_weak(&high, &last, n)) {}
}

static id record(id<MTLCommandBuffer> buffer, SEL sel) {
    atomic_fetch_add(&pending, 1);
    [buffer addCompletedHandler:^(id<MTLCommandBuffer> cb) {
        sample();
        fprintf(stderr, "AS_INTERVAL %.9f %.9f %lu\n",
                cb.GPUStartTime, cb.GPUEndTime, (unsigned long)cb.status);
        atomic_fetch_sub(&pending, 1);
    }];
    return ((id (*)(id, SEL))original)(buffer, sel);
}

int start_probe(void) {
    device = MTLCreateSystemDefaultDevice();
    if (!device || original) return 0;
    @autoreleasepool {
        id<MTLCommandQueue> q = [device newCommandQueue];
        Class cls = [[q commandBuffer] class];
        SEL sel = @selector(accelerationStructureCommandEncoder);
        Method m = class_getInstanceMethod(cls, sel);
        if (!m) return 0;
        original = method_getImplementation(m);
        // Confine instrumentation to this concrete command-buffer class in
        // this background Blender invocation. Don't mutate a superclass.
        class_replaceMethod(cls, sel, (IMP)record, method_getTypeEncoding(m));
    }
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{
        while (!atomic_load(&done)) {
            sample();
            usleep(2000);
        }
    });
    return 1;
}

unsigned long stop_probe(void) {
    for (int i=0; i<1000 && atomic_load(&pending); ++i) usleep(1000);
    sample();
    atomic_store(&done, true);
    return atomic_load(&pending) ? 0 : atomic_load(&high);
}
