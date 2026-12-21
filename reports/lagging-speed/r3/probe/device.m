#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
int main(void) { @autoreleasepool {
    id<MTLDevice> d = MTLCreateSystemDefaultDevice();
    if (!d) return 2;
    printf("%s stage=%d dispatch=%d\n",d.name.UTF8String,[d supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary],[d supportsCounterSampling:MTLCounterSamplingPointAtDispatchBoundary]);
    for (id<MTLCounterSet> s in d.counterSets) {
        printf("set %s:",s.name.UTF8String);
        for (id<MTLCounter> c in s.counters) printf(" %s,",c.name.UTF8String);
        MTLCounterSampleBufferDescriptor *desc=[MTLCounterSampleBufferDescriptor new];
        desc.counterSet=s;desc.storageMode=MTLStorageModeShared;desc.sampleCount=128;
        NSError *err=nil;
        id<MTLCounterSampleBuffer> buf=[d newCounterSampleBufferWithDescriptor:desc error:&err];
        printf(" available=%d %s\n",buf!=nil,err?err.description.UTF8String:"");
    }
} return 0; }
