use super::*;

#[test]
#[ignore = "requires the local Metal queue"]
fn feature_throughput_matches_mixed_glass_and_transparency() {
    autoreleasepool(|_| {
        let source = include_str!("../base.metal");
        let start = source.find("struct Aov {").unwrap();
        let end = source.find("inline void push_lobe(").unwrap();
        let shader = format!(
            r#"#include <metal_stdlib>
using namespace metal;
#define NB_PATH_FEATURES 1
inline float maxc(float3 v){{return max(v.x,max(v.y,v.z));}}
inline float avg3(float3 v){{return (v.x+v.y+v.z)/3.f;}}
{}
kernel void probe(device float4 *out [[buffer(0)]]) {{
    float f;
    Aov glass={{}},mixed={{}},rough={{}},empty={{}};
    feature_lobe(glass,float3(.25f,.5f,.75f),float3(1,0,0),0.f);
    float3 tp=deferred_albedo(glass,0.f,f);
    out[0]=float4(tp,f);
    feature_lobe(mixed,.25f,float3(0,1,0),1.f);
    feature_lobe(mixed,.75f,float3(1,0,0),0.f);
    float3 through=deferred_albedo(mixed,.125f,f);
    out[1]=float4(through,f);
    out[2]=float4(tp*mixed.diffuse*f,mixed.normal.y);
    feature_lobe(rough,1.f,float3(0,0,1),.075f);
    float3 stop=deferred_albedo(rough,0.f,f);
    out[3]=float4(stop,f);
    out[4]=float4(rough.diffuse,rough.nonspec_w);
    float3 pass=deferred_albedo(empty,float3(.5f,1,0),f);
    out[5]=float4(pass,f);
    out[6]=float4(deferred_albedo(empty,1.e-5f,f),0);
    out[7]=float4(first_guide_normal(mixed),length(first_guide_normal(empty)));
    out[8]=float4(first_guide_normal(glass),glass.sum_w);
}}"#,
            &source[start..end],
        );
        let d = system_default_device().unwrap();
        let lib = d
            .newLibraryWithSource_options_error(&NSString::from_str(&shader), None)
            .unwrap();
        let kernel = lib.newFunctionWithName(&NSString::from_str("probe")).unwrap();
        let pipeline = d.newComputePipelineStateWithFunction_error(&kernel).unwrap();
        let out = buf_with(&d, &[[0f32; 4]; 9]).unwrap();
        let queue = d.newCommandQueue().unwrap();
        let cmd = queue.commandBuffer().unwrap();
        let enc = cmd.computeCommandEncoder().unwrap();
        enc.setComputePipelineState(&pipeline);
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&out), 0, 0);
        }
        let size = MTLSize {
            width: 1,
            height: 1,
            depth: 1,
        };
        enc.dispatchThreads_threadsPerThreadgroup(size, size);
        enc.endEncoding();
        let [start, end] = complete(&cmd).unwrap();
        eprintln!("guide probe {:.3} ms", 1000. * (end - start));
        let values = unsafe { std::slice::from_raw_parts(out.contents().as_ptr().cast::<[f32; 4]>(), 9) };
        let expected = [
            [0.25, 0.5, 0.75, 0.],
            [0.5; 4],
            [0.03125, 0.0625, 0.09375, 0.25],
            [0., 0., 0., 1.],
            [0.5; 4],
            [0.5, 1., 0., 0.],
            [0.; 4],
            [0.75, 0.25, 0., 0.],
            [1., 0., 0., 0.5],
        ];
        for (v, e) in values.iter().flatten().zip(expected.iter().flatten()) {
            assert!((v - e).abs() < 1e-5, "{values:?}");
        }
    });
}
