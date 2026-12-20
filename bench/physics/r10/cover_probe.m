#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

static void require(BOOL ok, NSError *err) {
    if (!ok) {
        NSLog(@"Metal cover audit failed %@", err);
        exit(1);
    }
}

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc < 5) return 2;
        id<MTLDevice> dev=MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> q=[dev newCommandQueue];
        require(q!=nil,nil);
        NSData *tab=[NSData dataWithContentsOfFile:@(argv[1])];
        NSData *graph=[NSData dataWithContentsOfFile:@(argv[2])];
        NSUInteger count=(NSUInteger)atoi(argv[3]);
        require(tab.length>0 && graph.length==320 && count==640,nil);
        id<MTLBuffer> lut=[dev newBufferWithBytes:tab.bytes length:tab.length options:MTLResourceStorageModeShared];
        id<MTLBuffer> g=[dev newBufferWithBytes:graph.bytes length:graph.length options:MTLResourceStorageModeShared];
        id<MTLBuffer> out=[dev newBufferWithLength:count*16*sizeof(float) options:MTLResourceStorageModeShared];
        for(int i=4;i<argc;i++){
            NSError *err=nil;
            NSString *p=@(argv[i]);
            id<MTLLibrary> lib=[dev newLibraryWithURL:[NSURL fileURLWithPath:p] error:&err];
            require(lib!=nil,err);
            id<MTLFunction> f=[lib newFunctionWithName:@"audit_cover"];
            require(f!=nil,nil);
            id<MTLComputePipelineState> pipe=[dev newComputePipelineStateWithFunction:f error:&err];
            require(pipe!=nil,err);
            id<MTLCommandBuffer> buf=[q commandBuffer];
            id<MTLComputeCommandEncoder> enc=[buf computeCommandEncoder];
            [enc setComputePipelineState:pipe];
            [enc setBuffer:lut offset:0 atIndex:0];
            [enc setBuffer:g offset:0 atIndex:1];
            [enc setBuffer:out offset:0 atIndex:2];
            [enc dispatchThreads:MTLSizeMake(count,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
            [enc endEncoding];
            [buf commit];
            [buf waitUntilCompleted];
            require(buf.status==MTLCommandBufferStatusCompleted,buf.error);
            NSData *raw=[NSData dataWithBytes:out.contents length:out.length];
            require([raw writeToFile:[p stringByAppendingString:@".f32"] atomically:YES],nil);
        }
        puts(dev.name.UTF8String);
    }
    return 0;
}
