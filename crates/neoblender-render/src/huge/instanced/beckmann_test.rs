use super::*;

// Compare the actual visible-normal sampler with an independent uniform
// hemisphere integral of its outgoing PDF, including below-surface rejections.
#[test]
#[ignore = "requires the local Metal queue"]
fn beckmann_density_and_draw_agree() {
    autoreleasepool(|_| {
        let source = include_str!("../base.metal");
        let start = source.find("inline float2 beckmann_width(").unwrap();
        let end = source[start..].find("\n#endif").unwrap() + start;
        let shader = [
            r#"#include <metal_stdlib>
using namespace metal;
#define INV_PI_F 0.31830988618f
#define TAU_F 6.28318530718f
struct Lobe { float alpha; float4 axis; float3 n, weight, tint; };
inline float3 to_local(float3 v, float3 t, float3 b, float3 n) {
    return float3(dot(t,v),dot(b,v),dot(n,v));
}
inline void make_frame(float3, thread float3 &t, thread float3 &b) {
    t=float3(1,0,0); b=float3(0,1,0);
}
"#,
            &source[start..end],
            r#"
kernel void probe(device float4 *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    float2 u=(float2(i&255u, (i>>8u)&255u)+.5f)/256.f;
    float z=(i>>16u)==0u ? 1.f : .18f;
    Lobe l={.32f,float4(1,0,0,i>>17u ? .57f : 0.f),float3(0,0,1),1.f,.6f};
    float3 wi=float3(sqrt(1.f-z*z),0,z);
    float3 h=beckmann_visible(wi,beckmann_width(l),u);
    float3 draw=reflect(-wi,h);
    float3 wo=float3(sqrt(1.f-u.x*u.x)*float2(cos(TAU_F*u.y),sin(TAU_F*u.y)),u.x);
    float pdf=beckmann_glossy(l,wi,wo,normalize(wi+wo)).w;
    out[i]=float4(draw.z>0.f ? 1.f : 0.f, max(0.f,draw.z), TAU_F*pdf, TAU_F*pdf*wo.z);
}"#,
        ]
        .concat();
        let d = system_default_device().unwrap();
        let lib = d
            .newLibraryWithSource_options_error(&NSString::from_str(&shader), None)
            .unwrap();
        let kernel = lib.newFunctionWithName(&NSString::from_str("probe")).unwrap();
        let pipeline = d.newComputePipelineStateWithFunction_error(&kernel).unwrap();
        const N: usize = 256 * 256;
        let out = buf_with(&d, &vec![[0f32; 4]; 3 * N]).unwrap();
        let queue = d.newCommandQueue().unwrap();
        let cmd = queue.commandBuffer().unwrap();
        let enc = cmd.computeCommandEncoder().unwrap();
        enc.setComputePipelineState(&pipeline);
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&out), 0, 0);
        }
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        enc.dispatchThreads_threadsPerThreadgroup(size(3 * N), size(64));
        enc.endEncoding();
        let [start, end] = complete(&cmd).unwrap();
        eprintln!("Beckmann probe {:.3} ms", 1000. * (end - start));
        let values = unsafe { std::slice::from_raw_parts(out.contents().as_ptr().cast::<[f32; 4]>(), 3 * N) };
        for batch in values.chunks_exact(N) {
            let mean = |i: usize| batch.iter().map(|v| f64::from(v[i])).sum::<f64>() / N as f64;
            for i in 0..2 {
                let (sampled, integrated) = (mean(i), mean(i + 2));
                assert!((sampled - integrated).abs() < 0.006, "{sampled} vs {integrated}");
            }
        }
    });
}
