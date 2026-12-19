//! Exercise the actual Metal sampling helper, without the image pipeline.
//! Integrate the two proposal uniforms on a rectangular grid. In a slab,
//! E[escape] = T and E[scatter] = (1-T) sigma_s / sigma_t for every guide.
use super::*;

#[test]
#[ignore = "run through bench/core/quiet.py on a Metal GPU"]
fn guided_slab_conserves_rgb() {
    objc2::rc::autoreleasepool(|_| {
        let g = gpu().unwrap();
        let source = format!(
            "{SRC}\n{}",
            r#"
kernel void slab_response(device const float4 *inputs [[buffer(0)]],
                          device float4 *out [[buffer(1)]],
                          uint3 i [[thread_position_in_grid]]) {
    float4 a=inputs[3*i.z], b=inputs[3*i.z+1], prior=inputs[3*i.z+2];
    float3 w=1.f;
    float t=0.f;
    float2 u=(float2(i.xy)+0.5f)/float2(256.f,1024.f);
    bool scatter=guide_span(a.xyz,b.xyz,a.w,float3(0.62f,1.02f,0.81f),prior.xyz,u,w,t);
    uint id=(i.z*1024u+i.y)*256u+i.x;
    out[id]=float4(w,t>=0.f && t<=a.w ? float(scatter) : -1.f);
}"#
        );
        let options = MTLCompileOptions::new();
        options.setMathMode(MTLMathMode::Fast);
        let lib = g
            .dev
            .newLibraryWithSource_options_error(&NSString::from_str(&source), Some(&options))
            .unwrap();
        let func = lib.newFunctionWithName(&NSString::from_str("slab_response")).unwrap();
        let pipeline = g.dev.newComputePipelineStateWithFunction_error(&func).unwrap();
        let cases: [[[f32; 4]; 3]; 6] = [
            [[1.1, 2.8, 0.8, 0.55], [0.7, 0.65, 0.45, 0.], [-1.; 4]],
            [[1.1, 2.8, 0.8, 0.55], [0.7, 0.65, 0.45, 0.], [0., 1.2, 0.56, 0.]],
            [[2.0, 0., 1.8, 0.41], [0.86, 0., 0.2, 0.], [1.5, 0.6, 0.3, 0.]],
            [[0.4, 0.25, 0.08, 3.6], [0.; 4], [0.9; 4]],
            [[0.; 4], [0.; 4], [0.; 4]],
            [[0.15, 0.2, 0.3, 2.7], [0.15, 0.2, 0.3, 0.], [0.; 4]],
        ];
        const N: usize = 256 * 1024;
        let input = buf_with(&g.dev, &cases).unwrap();
        let dst = g
            .dev
            .newBufferWithLength_options(cases.len() * N * 16, MTLResourceOptions::StorageModeShared)
            .unwrap();
        let cb = g.queue.commandBuffer().unwrap();
        let enc = cb.computeCommandEncoder().unwrap();
        enc.setComputePipelineState(&pipeline);
        // SAFETY: both buffers contain contiguous float4 elements, and
        // each grid coordinate addresses one unique destination element.
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&input), 0, 0);
            enc.setBuffer_offset_atIndex(Some(&dst), 0, 1);
        }
        enc.dispatchThreads_threadsPerThreadgroup(
            MTLSize {
                width: 256,
                height: 1024,
                depth: cases.len(),
            },
            MTLSize {
                width: 16,
                height: 8,
                depth: 1,
            },
        );
        enc.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();
        assert_eq!(cb.status(), MTLCommandBufferStatus::Completed);
        // SAFETY: all writes are complete and visible in shared memory.
        let data = unsafe { std::slice::from_raw_parts(dst.contents().as_ptr().cast::<[f32; 4]>(), cases.len() * N) };
        for (index, ([ext, scatter, _], observed)) in cases.iter().zip(data.chunks_exact(N)).enumerate() {
            let mut sums = [[0f64; 3]; 2];
            for z in observed {
                assert!(z[3] == 0. || z[3] == 1.);
                for k in 0..3 {
                    assert!(z[k].is_finite() && z[k] >= 0.);
                    sums[z[3] as usize][k] += f64::from(z[k]) / N as f64;
                }
            }
            let mut worst = 0f64;
            for k in 0..3 {
                let tr = f64::from(-ext[k] * ext[3]).exp();
                let scattered = if ext[k] > 0. {
                    (1. - tr) * f64::from(scatter[k] / ext[k])
                } else {
                    0.
                };
                worst = worst.max((sums[0][k] - tr).abs()).max((sums[1][k] - scattered).abs());
            }
            println!("guide slab {index} max error {worst:.7}");
            assert!(worst < 0.005, "{sums:?}");
        }
    });
}
