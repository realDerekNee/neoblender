// Isolated AS command, linked to the exact same hard guard as the review build.
// Four matched interventions. Never submit another build after a guard failure.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <time.h>
#include <unistd.h>

static uint64_t ticks(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }
#define REQUIRE(x) do { if (!(x)) { fprintf(stderr, "probe check line %d\n", __LINE__); return 2; } } while (0)
int main(int argc, char **argv) {
    @autoreleasepool {
        REQUIRE(argc == 6);
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        REQUIRE(device && device.supportsRaytracing);
        id<MTLCommandQueue> q = [device newCommandQueue];
        NSData *raw = [NSData dataWithContentsOfFile:@(argv[1])];
        NSUInteger bytes = strtoull(argv[2], NULL, 10);
        NSUInteger origin = strtoull(argv[3], NULL, 10);
        NSUInteger n[] = {atoi(argv[4]), atoi(argv[5])};
        int k = n[1] ? 2 : 1;
        REQUIRE(q && n[0] && n[0]+n[1] <= 8192 && raw.length == 96*(n[0]+n[1]));
        REQUIRE(bytes <= (1ULL<<30) && origin <= bytes-raw.length && bytes >= raw.length);
        fprintf(stderr, "WORKER pid=%d uptime_ns=%llu realtime_ns=%llu length=%lu offset=%lu\n",
                getpid(),ticks(),clock_gettime_nsec_np(CLOCK_REALTIME),bytes,origin);
        id<MTLBuffer> v = nil, scratch[2] = {};
        id<MTLAccelerationStructure> dst[2] = {};
        // B=seed all, R=reuse all, V=fresh shared vertices, D=fresh AS,
        // S=fresh private scratch, P=production (fresh AS and scratch).
        const char *order = "BRVRDRSRPRPRSRDRVRVRPRDRSR" "SRDRPRVR";
        for (unsigned i=0; order[i]; ++i) @autoreleasepool {
            char mode=order[i];
            uint64_t start=ticks();
            if (mode=='B' || mode=='V') {
                v=[device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
                REQUIRE(v);
                memcpy((char *)v.contents+origin,raw.bytes,raw.length);
            }
            uint64_t uploaded=ticks();
            id<MTLCommandBuffer> cb = [q commandBuffer];
            cb.label = [NSString stringWithFormat:@"probe-%u-%c",i,mode];
            id<MTLAccelerationStructureCommandEncoder> enc=[cb accelerationStructureCommandEncoder];
            REQUIRE(cb && enc);
            NSUInteger tmp=0;
            for (int j=0;j<k;++j) {
                MTLAccelerationStructureTriangleGeometryDescriptor *tri =
                    [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
                tri.vertexBuffer=v;
                tri.vertexStride=32;
                tri.vertexBufferOffset=origin+(j?n[0]*96:0);
                tri.triangleCount=n[j];
                tri.opaque=YES;
                tri.allowDuplicateIntersectionFunctionInvocation=NO;
                MTLPrimitiveAccelerationStructureDescriptor *desc =
                    [MTLPrimitiveAccelerationStructureDescriptor descriptor];
                desc.geometryDescriptors=@[tri];
                desc.usage=MTLAccelerationStructureUsagePreferFastBuild;
                MTLAccelerationStructureSizes sizes=[device accelerationStructureSizesWithDescriptor:desc];
                tmp+=sizes.buildScratchBufferSize;
                if (mode=='B' || mode=='P' || mode=='D')
                    dst[j]=[device newAccelerationStructureWithSize:sizes.accelerationStructureSize];
                if (mode=='B' || mode=='P' || mode=='S')
                    scratch[j]=[device newBufferWithLength:MAX(16,sizes.buildScratchBufferSize)
                                                options:MTLResourceStorageModePrivate];
                REQUIRE(dst[j] && scratch[j]);
                [enc buildAccelerationStructure:dst[j] descriptor:desc scratchBuffer:scratch[j] scratchBufferOffset:0];
            }
            [enc endEncoding];
            REQUIRE(tmp==(k==1 ? 206144 : 112512));
            // Register first so the failure row survives the guard's _exit(91).
            uint64_t commit=ticks();
            [cb addCompletedHandler:^(id<MTLCommandBuffer> b) {
                fprintf(stderr,"BUILD i=%u mode=%c scratch=%lu start=%llu upload=%llu commit=%llu gpu_start=%.9f gpu_end=%.9f completed=%llu ms=%.6f status=%lu\n",
                        i,mode,tmp,start,uploaded,commit,b.GPUStartTime,b.GPUEndTime,ticks(),
                        (b.GPUEndTime-b.GPUStartTime)*1000,(unsigned long)b.status);
            }];
            [cb commit];
            [cb waitUntilCompleted];
            REQUIRE(cb.status == MTLCommandBufferStatusCompleted);
            usleep(37000 + (i*7133)%26000);
        }
    }
    return 0;
}
