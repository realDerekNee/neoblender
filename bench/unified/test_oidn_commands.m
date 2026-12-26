// Offline test of the R26 OIDN observer. Only stand-in buffers are allocated.
// Link the real observer directly. This program never asks for a Metal device.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <assert.h>

extern void nb_oidn_watch_buffer(void *);
extern void *nb_oidn_window_begin(void);
extern void nb_oidn_window_end(void *);

@interface FakeBuffer : NSObject
@property(nonatomic) MTLCommandBufferStatus status;
@property(nonatomic) double GPUStartTime, GPUEndTime;
@property(nonatomic) int commits;
@property(nonatomic, copy) MTLCommandBufferHandler ready;
@property(nonatomic) BOOL later;
- (void)addCompletedHandler:(MTLCommandBufferHandler)f;
- (void)commit;
- (void)finish;
@end
@implementation FakeBuffer
- (void)addCompletedHandler:(MTLCommandBufferHandler)f {
    assert(!self.ready);
    self.ready = f;
}
- (void)finish {
    if (self.ready) self.ready((id<MTLCommandBuffer>)self);
    self.ready = nil;
}
- (void)commit {
    ++_commits;
    if (!self.later) [self finish];
}
@end
@interface LocalBuffer : FakeBuffer
@end
@implementation LocalBuffer
@end

int main(void) {
    @autoreleasepool {
        LocalBuffer *a = [LocalBuffer new];
        FakeBuffer *outside = [FakeBuffer new];
        nb_oidn_watch_buffer((__bridge void *)a);
        a.status = outside.status = MTLCommandBufferStatusCompleted;
        a.GPUStartTime = outside.GPUStartTime = 5;
        a.GPUEndTime = outside.GPUEndTime = 6;
        [a commit]; // trace outside the OIDN window
        void *one = nb_oidn_window_begin();
        [outside commit]; // inherited method in the parent class must be untouched
        a.GPUEndTime = 5.099999;
        [a commit];
        a.GPUEndTime = 5.005;
        [a commit];
        nb_oidn_window_end(one);
        void *two = nb_oidn_window_begin();
        a.later = YES;
        a.GPUEndTime = 5.1;
        [a commit];
        nb_oidn_window_end(two);
        void *three = nb_oidn_window_begin();
        [a finish]; // belongs to window two, despite out-of-order completion
        a.later = NO;
        a.GPUEndTime = 5.141551;
        [a commit];
        nb_oidn_window_end(three);
        void *four = nb_oidn_window_begin();
        a.status = MTLCommandBufferStatusError;
        [a commit];
        nb_oidn_window_end(four);
        nb_oidn_window_end(nb_oidn_window_begin()); // missing coverage
        void *six = nb_oidn_window_begin();
        void *seven = nb_oidn_window_begin();
        a.status = MTLCommandBufferStatusCompleted;
        a.GPUEndTime = 5.004;
        [a commit];
        nb_oidn_window_end(seven);
        nb_oidn_window_end(six);
        assert(a.commits == 7 && outside.commits == 1);
    }
    return 0;
}
