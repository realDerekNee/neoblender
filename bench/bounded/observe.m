// Linked into measurement executables only. Include OIDN's own Metal queues.
// Record raw host-clock seconds only after completion. Do not drain, split,
// alter the encoder or substitute CPU wall time for overlapping commands.
#import <Metal/Metal.h>
#import <objc/runtime.h>
#import <stdatomic.h>

static void (*submit)(id, SEL);
static atomic_uint serial;
static FILE *logfile;
static int frame = -1;
static char section[128] = "setup";

void mark_gpu(int index, const char *name) {
    if (!logfile) return;
    flockfile(logfile);
    if (index >= 0) frame = index;
    snprintf(section, sizeof section, "%s", name);
    funlockfile(logfile);
}

static void measure(id<MTLCommandBuffer> command, SEL selector) {
    unsigned n = atomic_fetch_add(&serial, 1);
    NSString *label = command.label;
    flockfile(logfile);
    fprintf(logfile, "B\t%u\t%d\t%s\t%s\n", n, frame, section, label.UTF8String ?: "");
    funlockfile(logfile);
    [command addCompletedHandler:^(id<MTLCommandBuffer> c) {
        fprintf(logfile, "E\t%u\t%u\t%.9f\t%.9f\n", n, (unsigned)c.status, c.GPUStartTime, c.GPUEndTime);
    }];
    submit(command, selector);
}

__attribute__((constructor)) static void install(void) {
    const char *path = getenv("NB_GPU_LOG");
    if (!path) return;
    @autoreleasepool {
        id<MTLCommandQueue> q = [MTLCreateSystemDefaultDevice() newCommandQueue];
        id<MTLCommandBuffer> cb = [q commandBuffer];
        Method m = class_getInstanceMethod(object_getClass(cb), @selector(commit));
        if (!m || !(logfile = fopen(path, "wx"))) abort();
        setvbuf(logfile, NULL, _IOLBF, 0);
        submit = (void *)method_setImplementation(m, (IMP)measure);
    }
}
