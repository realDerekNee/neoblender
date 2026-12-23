//! Exercise the actual Metal sampling helper, without the image pipeline.
//! Integrate the two proposal uniforms on a rectangular grid. In a slab,
//! E[escape] = T and E[scatter] = (1-T) sigma_s / sigma_t for every guide.
use super::*;

// SAFETY: test kernels must write one float4 per invocation and only read
// the supplied input layout. No production entry point uses this harness.
fn run_probe<T: Copy>(code: &str, cases: &[T], [width, height, depth]: [usize; 3], check: impl FnOnce(&[[f32; 4]])) {
    objc2::rc::autoreleasepool(|_| {
        let n = width * height * depth;
        let g = gpu().unwrap();
        let source = format!("{SRC}\n{code}");
        let options = MTLCompileOptions::new();
        options.setMathMode(MTLMathMode::Fast);
        let lib = g
            .dev
            .newLibraryWithSource_options_error(&NSString::from_str(&source), Some(&options))
            .unwrap();
        // Global feature masks in SRC now depend on a function constant.
        // Select the generic shutter path explicitly even for helper kernels.
        let fc = MTLFunctionConstantValues::new();
        let mask = 0u32;
        // SAFETY: Metal copies the one UInt immediately. Index 14 is FC_SHUTTER.
        unsafe {
            fc.setConstantValue_type_atIndex(NonNull::from(&mask).cast(), MTLDataType::UInt, 14);
        }
        let func = lib
            .newFunctionWithName_constantValues_error(&NSString::from_str("probe"), &fc)
            .unwrap();
        let pipeline = g.dev.newComputePipelineStateWithFunction_error(&func).unwrap();
        let input = buf_with(&g.dev, cases).unwrap();
        let dst = g
            .dev
            .newBufferWithLength_options(n * 16, MTLResourceOptions::StorageModeShared)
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
            MTLSize { width, height, depth },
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
        let data = unsafe { std::slice::from_raw_parts(dst.contents().as_ptr().cast::<[f32; 4]>(), n) };
        check(data);
    });
}

#[test]
#[ignore = "run through bench/core/quiet.py on a Metal GPU"]
fn guided_slab_conserves_rgb() {
    let code = r#"
kernel void probe(device const float4 *inputs [[buffer(0)]],
                          device float4 *out [[buffer(1)]],
                          uint3 i [[thread_position_in_grid]]) {
    float4 a=inputs[3*i.z], b=inputs[3*i.z+1], prior=inputs[3*i.z+2];
    float3 w=1.f;
    float t=0.f;
    float2 u=(float2(i.xy)+0.5f)/float2(256.f,1024.f);
    bool scatter=guide_span(a.xyz,b.xyz,a.w,float3(0.62f,1.02f,0.81f),prior.xyz,u,w,t);
    uint id=(i.z*1024u+i.y)*256u+i.x;
    out[id]=float4(w,t>=0.f && t<=a.w ? float(scatter) : -1.f);
}"#;
    let cases: [[[f32; 4]; 3]; 6] = [
        [[1.1, 2.8, 0.8, 0.55], [0.7, 0.65, 0.45, 0.], [-1.; 4]],
        [[1.1, 2.8, 0.8, 0.55], [0.7, 0.65, 0.45, 0.], [0., 1.2, 0.56, 0.]],
        [[2.0, 0., 1.8, 0.41], [0.86, 0., 0.2, 0.], [1.5, 0.6, 0.3, 0.]],
        [[0.4, 0.25, 0.08, 3.6], [0.; 4], [0.9; 4]],
        [[0.; 4], [0.; 4], [0.; 4]],
        [[0.15, 0.2, 0.3, 2.7], [0.15, 0.2, 0.3, 0.], [0.; 4]],
    ];
    const N: usize = 256 * 1024;
    run_probe(code, &cases, [256, 1024, cases.len()], |data| {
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

/// The two legs of the prism allow re-entry on one ray. Compare the
/// optimized forward walk, signed integral and initial medium against the
/// independent CPU implementation, including rays ending inside the mesh.
#[test]
#[ignore = "run through bench/core/quiet.py on a Metal GPU"]
fn concave_intervals_match_cpu() {
    let code = r#"
kernel void probe(device const float4 *tree [[buffer(0)]],
                  device float4 *out [[buffer(1)]],
                  uint i [[thread_position_in_grid]]) {
    uint offset=uint(tree[0].w)+2u*i;
    float3 o=tree[offset].xyz, d=tree[offset+1u].xyz;
    float end=tree[offset].w;
    CrossingsG hit=crossings(tree,o,d,0.f,end);
    float3 initial=float3(hit.len,min(hit.next,end),float(hit.inside));
    float cursor=0.f, path=0.f;
    for(uint k=0u;k<12u && cursor<end;k++){
        float next=min(hit.next,end);
        if(hit.inside)path+=next-cursor;
        cursor=next;
        if(cursor<end)advance_boundary(tree,o,d,cursor,end,hit);
    }
    out[i]=float4(initial,cursor<end ? -1.f : path);
}"#;
    let shell = neoblender_ir::Boundary::new(neoblender_kernel::extrude_polygon(
        &[
            [-2., -1.],
            [2., -1.],
            [2., 1.],
            [1., 1.],
            [1., 0.],
            [-1., 0.],
            [-1., 1.],
            [-2., 1.],
        ],
        1.,
    ))
    .unwrap();
    let mut data = shell.rows().to_vec();
    assert_eq!(data.len(), data[0][3] as usize);
    let mut expected = Vec::new();
    // Axis-aligned seam crossings, then non-axis-aligned clipped segments
    // hitting all dominant directions and starting in different media.
    for sign in [-1., 1.] {
        for (o, d) in [
            ([-3. * sign, 0.5, 0.], [sign, 0., 0.]),
            ([-3. * sign, 0.51, -0.14], [sign, 0.013, 0.075]),
            ([-1.42 * sign, 0.34, 0.1], [sign, 0., 0.]),
            ([-1.42 * sign, -0.31, 0.1], [sign, 0.04, 0.02]),
            ([1.58, -1.8 * sign, -0.19], [0.06, sign, -0.03]),
            ([0.2, -1.8 * sign, -0.09], [-0.07, sign, 0.04]),
            ([0.3, -0.5, -1.1 * sign], [0.15, 0.014, sign]),
            ([0.3, 0.5, -1.1 * sign], [0., 0., sign]),
        ] {
            for j in 0..64 {
                let end = (j as f32 + 0.37) * 0.1;
                let x = shell.crossings(o, d, 0., end);
                data.push([o[0], o[1], o[2], end]);
                data.push([d[0], d[1], d[2], 0.]);
                expected.push([x.distance, x.next.min(end), u8::from(x.inside) as f32, x.distance]);
            }
        }
    }
    assert!((expected[63][0] - 2.).abs() < 1e-5);
    run_probe(code, &data, [expected.len(), 1, 1], |sample| {
        let mut worst = 0.0f32;
        for (i, (gpu, cpu)) in sample.iter().zip(&expected).enumerate() {
            for j in 0..4 {
                let diff = (gpu[j] - cpu[j]).abs();
                assert!(diff < 2e-5, "ray {i} CPU {cpu:?}, GPU {gpu:?}");
                worst = worst.max(diff);
            }
        }
        println!("mesh intervals {} max error {worst:.7}", expected.len());
    });
}

#[test]
#[ignore = "hold the shared Metal timing lock"]
fn sharp_glass_does_not_enable_volume_history() {
    let code = r#"
kernel void probe(constant Params *p [[buffer(0)]], device float4 *out [[buffer(1)]],
                  uint i [[thread_position_in_grid]]) {
    out[i] = float4(float(sharp_caustics(p[i])), float(collect_flights(p[i])),
                    float(p[i].flight_guide), float(sizeof(Params)));
}"#;
    let mut cases = [Params::default(); 8];
    for (i, p) in cases.iter_mut().enumerate() {
        p.guide_mode = ((i & 1) as u32) << 9;
        p.flight_guide = ((i >> 1) & 1) as u32;
        p.sample_start = if i < 4 { 127 } else { 128 };
    }
    run_probe(code, &cases, [cases.len(), 1, 1], |out| {
        for (p, actual) in cases.iter().zip(out) {
            let sharp = u32::from(p.guide_mode & 0x200 != 0);
            let collect = u32::from(p.flight_guide != 0 && p.sample_start < 128);
            assert_eq!(
                *actual,
                [
                    sharp as f32,
                    collect as f32,
                    p.flight_guide as f32,
                    std::mem::size_of::<Params>() as f32
                ]
            );
        }
    });
}
