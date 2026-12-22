use super::*;

#[test]
#[ignore = "requires the local Metal queue"]
fn range_proposal_retains_visible_edges_and_ignores_nonmonotone_profiles() {
    autoreleasepool(|_| {
        let source = include_str!("../instanced.metal");
        let function = |signature| {
            let a = source.find(signature).unwrap();
            let b = a + source[a..].find("\n}").unwrap() + 2;
            &source[a..b]
        };
        let shader = format!(
            r#"#include <metal_stdlib>
using namespace metal;
#define NB_LAMP_RANGE 1
#define NB_CLAMP_LAMPS 1
struct LampData {{float4 center,x,y,z,power,range;}};
inline float maxc(float3 v){{return max(v.x,max(v.y,v.z));}}
{}
{}
{}
{}
kernel void probe(constant LampData *l, device float4 *out, uint i [[thread_position_in_grid]]) {{
    // The centre is out of range at P1, but the near edge still emits.
    out[i]=float4(light_importance(l[i],float3(0,0,1),0u),
                  light_importance(l[i],float3(2,0,1),0u),
                  light_importance(l[i],float3(4,0,1),0u),
                  light_importance(l[i],float3(0,0,-1),0u));
}}"#,
            function("inline float lamp_range("),
            function("inline float3 receiver_dir("),
            function("inline uint lamp_kind("),
            function("inline float light_importance(")
        );
        let d = system_default_device().unwrap();
        let lib = d
            .newLibraryWithSource_options_error(&NSString::from_str(&shader), None)
            .unwrap();
        let kernel = lib.newFunctionWithName(&NSString::from_str("probe")).unwrap();
        let pipeline = d.newComputePipelineStateWithFunction_error(&kernel).unwrap();
        let lights = [[0f32, 0., 1., 1.], [0., 0.5, 1., 0.], [0., 0.5, 0., 1.]].map(|range| {
            [
                [0.; 4],
                [1., 0., 0., 2.],
                [0., 1., 0., 2.],
                [0., 0., 1., 1.],
                [1.; 4],
                range,
            ]
        });
        let lamp = buf_with(&d, &lights).unwrap();
        let out = buf_with(&d, &[[0f32; 4]; 3]).unwrap();
        let queue = d.newCommandQueue().unwrap();
        let cmd = queue.commandBuffer().unwrap();
        let enc = cmd.computeCommandEncoder().unwrap();
        enc.setComputePipelineState(&pipeline);
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&lamp), 0, 0);
            enc.setBuffer_offset_atIndex(Some(&out), 0, 1);
        }
        let size = MTLSize {
            width: 3,
            height: 1,
            depth: 1,
        };
        enc.dispatchThreads_threadsPerThreadgroup(size, size);
        enc.endEncoding();
        let [start, end] = complete(&cmd).unwrap();
        eprintln!("range probe {:.3} ms", 1000. * (end - start));
        let r = unsafe { std::slice::from_raw_parts(out.contents().as_ptr().cast::<[f32; 4]>(), 3) };
        assert_eq!(r[0], r[2]);
        assert!((r[1][0] / r[0][0] - 0.5).abs() < 1e-5);
        assert!(r[1][1] > 0. && r[1][1] < r[0][1]);
        assert!(r[0][2] > 0. && r[1][2] == 0.);
        assert!(r.iter().all(|v| v[3] == 0.));
    });
}
