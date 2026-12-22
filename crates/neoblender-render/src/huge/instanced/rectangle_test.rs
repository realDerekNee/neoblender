use super::*;

#[test]
#[ignore = "requires the local Metal queue"]
fn rectangular_light_inverts_solid_angle_and_agrees_with_hit_pdf() {
    autoreleasepool(|_| {
        let source = include_str!("../instanced.metal");
        let start = source.find("inline float rectangle_solid_angle(").unwrap();
        let body = source[start..].split_once("\n}").unwrap().0;
        let shader = format!(
            r#"#include <metal_stdlib>
using namespace metal;
struct LampData {{float4 x,y,z;}};
{body}
}}
kernel void probe(constant LampData &l, device float4 *out, uint i [[thread_position_in_grid]]) {{
    float3 d=float3(.3f,-.2f,-.75f);
    float2 xi=(float2(i%16,i/16)+.5f)/16.f;
    float3 offset=0,unused=0;
    float draw=rectangle_solid_angle(l,d,xi,offset);
    float hit=rectangle_solid_angle(l,d,float2(-1),unused);
    out[i]=float4(offset.xy,draw,hit);
    if(i==0)out[256]=float4(rectangle_solid_angle(l,float3(0,0,-1000),xi,unused),
                             rectangle_solid_angle(l,float3(1,0,0),xi,unused),unused.xy);
}}"#
        );
        let d = system_default_device().unwrap();
        let lib = d
            .newLibraryWithSource_options_error(&NSString::from_str(&shader), None)
            .unwrap();
        let kernel = lib.newFunctionWithName(&NSString::from_str("probe")).unwrap();
        let pipeline = d.newComputePipelineStateWithFunction_error(&kernel).unwrap();
        let lamp = buf_with(&d, &[[1f32, 0., 0., 2.], [0., 1., 0., 1.], [0., 0., 1., 0.]]).unwrap();
        let out = buf_with(&d, &[[0f32; 4]; 257]).unwrap();
        let queue = d.newCommandQueue().unwrap();
        let cmd = queue.commandBuffer().unwrap();
        let enc = cmd.computeCommandEncoder().unwrap();
        enc.setComputePipelineState(&pipeline);
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&lamp), 0, 0);
            enc.setBuffer_offset_atIndex(Some(&out), 0, 1);
        }
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        enc.dispatchThreads_threadsPerThreadgroup(size(256), size(32));
        enc.endEncoding();
        let [start, end] = complete(&cmd).unwrap();
        eprintln!("rectangle probe {:.3} ms", 1000. * (end - start));
        let samples = unsafe { std::slice::from_raw_parts(out.contents().as_ptr().cast::<[f32; 4]>(), 257) };
        assert_eq!(samples[256], [0.; 4]);
        // Independent atan2 area formula evaluated in double precision.
        let angle = |x: f64, y: f64| (x * y).atan2(0.75 * (x * x + y * y + 0.75 * 0.75).sqrt());
        let area = |x| angle(x, 0.3) - angle(x, -0.7);
        let omega = area(1.3) - area(-0.7);
        for (i, &[dx, dy, draw, hit]) in samples[..256].iter().enumerate() {
            assert!(dx.abs() <= 1. && dy.abs() <= 0.5);
            assert!((hit - draw).abs() < 1e-6 && (f64::from(draw) - omega).abs() < 1e-5);
            let x = 0.3 + f64::from(dx);
            let y = f64::from(dy) - 0.2;
            let vertical = |v: f64| v / (0.75 * 0.75 + x * x + v * v).sqrt();
            let u = (area(x) - area(-0.7)) / omega;
            let v = (vertical(y) - vertical(-0.7)) / (vertical(0.3) - vertical(-0.7));
            assert!((u - ((i % 16) as f64 + 0.5) / 16.).abs() < 2e-5);
            assert!((v - ((i / 16) as f64 + 0.5) / 16.).abs() < 2e-5);
        }
    });
}
