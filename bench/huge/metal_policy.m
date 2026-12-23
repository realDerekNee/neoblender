// Opt-in experiment for an isolated background Blender process. Set the
// build preference before Metal sizes and builds each acceleration structure.
// Cycles still owns geometry, compaction, ray traversal, shading and sampling.
// There are no changes to the installed app or to any other Blender process.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/runtime.h>
#import <stdatomic.h>

typedef MTLAccelerationStructureSizes (*SizeFn)(id, SEL, MTLAccelerationStructureDescriptor *);
static SizeFn originalSizes;
static Class deviceClass;
static SEL sizeSelector;
static atomic_ulong counts[8];
static NSUInteger policy;

static MTLAccelerationStructureSizes sizes(id dev, SEL sel, MTLAccelerationStructureDescriptor *desc) {
    @synchronized(desc) {
        NSUInteger before = desc.usage;
        BOOL top = [desc isKindOfClass:[MTLInstanceAccelerationStructureDescriptor class]];
        BOOL mesh = [desc isKindOfClass:[MTLPrimitiveAccelerationStructureDescriptor class]];
        if (top || mesh) {
            unsigned kind = top ? 0 : 1;
            atomic_fetch_add(&counts[kind], 1);
            if (before & MTLAccelerationStructureUsagePreferFastBuild)
                atomic_fetch_add(&counts[2+kind], 1);
            if (mesh) {
                for (MTLAccelerationStructureGeometryDescriptor *g in
                     ((MTLPrimitiveAccelerationStructureDescriptor *)desc).geometryDescriptors) {
                    if ([g isKindOfClass:[MTLAccelerationStructureTriangleGeometryDescriptor class]])
                        atomic_fetch_add(&counts[6], ((MTLAccelerationStructureTriangleGeometryDescriptor *)g).triangleCount);
                    if (@available(macOS 14.0,*)) {
                        if ([g isKindOfClass:[MTLAccelerationStructureCurveGeometryDescriptor class]])
                            atomic_fetch_add(&counts[7], ((MTLAccelerationStructureCurveGeometryDescriptor *)g).segmentCount);
                    }
                }
            }
            // Keep refit, motion, instance and extended-limit flags unchanged.
            NSUInteger wish = before;
            if (policy) {
                wish &= ~MTLAccelerationStructureUsagePreferFastBuild;
                if (@available(macOS 26.0,*)) {
                    wish &= ~(MTLAccelerationStructureUsagePreferFastIntersection |
                              MTLAccelerationStructureUsageMinimizeMemory);
                    if (policy==2) wish |= MTLAccelerationStructureUsagePreferFastIntersection;
                    if (policy==3) wish |= MTLAccelerationStructureUsageMinimizeMemory;
                }
                if (policy==1) wish |= MTLAccelerationStructureUsagePreferFastBuild;
                if (wish != before) {
                    desc.usage = wish;
                    atomic_fetch_add(&counts[4+kind],1);
                }
            }
        }
    }
    return originalSizes(dev,sel,desc);
}

int begin_build_policy(unsigned wanted) {
    if (wanted>3 || originalSizes) return 0;
    if (wanted>1) {
        if (@available(macOS 26.0,*)) {} else return 0;
    }
    id<MTLDevice> dev=MTLCreateSystemDefaultDevice();
    if (!dev || !dev.supportsRaytracing) return 0;
    deviceClass=[dev class];
    sizeSelector=@selector(accelerationStructureSizesWithDescriptor:);
    Method method=class_getInstanceMethod(deviceClass,sizeSelector);
    if (!method) return 0;
    policy=wanted;
    originalSizes=(SizeFn)method_getImplementation(method);
    class_replaceMethod(deviceClass,sizeSelector,(IMP)sizes,method_getTypeEncoding(method));
    return 1;
}

unsigned long build_stat(unsigned index) {
    return index<8 ? atomic_load(&counts[index]) : 0;
}
