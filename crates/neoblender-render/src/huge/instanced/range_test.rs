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
{}
kernel void probe(constant LampData *l, device float4 *out, uint i [[thread_position_in_grid]]) {{
    // The centre is out of range at P1, but the near edge still emits.
    out[i]=float4(light_importance(l[i],float3(0,0,1),0u),
                  light_importance(l[i],float3(2,0,1),0u),
                  light_importance(l[i],float3(4,0,1),0u),
                  light_importance(l[i],float3(0,0,-1),0u));
    out[i+3]=float4(draw_importance(l[i],float3(0,0,1),0u,true),
                    draw_importance(l[i],float3(2,0,1),0u,false),
                    draw_importance(l[i],float3(4,0,1),0u,true),
                    draw_importance(l[i],float3(0,0,-1),0u,true));
}}"#,
            function("inline float lamp_range("),
            function("inline float3 receiver_dir("),
            function("inline uint lamp_kind("),
            function("inline float light_importance("),
            function("inline float draw_importance(")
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
        let out = buf_with(&d, &[[0f32; 4]; 6]).unwrap();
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
        let r = unsafe { std::slice::from_raw_parts(out.contents().as_ptr().cast::<[f32; 4]>(), 6) };
        assert_eq!(r[0], r[2]);
        assert!((r[1][0] / r[0][0] - 0.5).abs() < 1e-5);
        assert!(r[1][1] > 0. && r[1][1] < r[0][1]);
        assert!(r[0][2] > 0. && r[1][2] == 0.);
        assert!(r.iter().all(|v| v[3] == 0.));
        for (source, draw) in r[..3].iter().zip(&r[3..]) {
            assert_eq!(draw[1], source[1]);
            for i in [0, 2] {
                assert_eq!(draw[i] == 0., source[i] == 0.);
                assert!((draw[i].powi(2) - source[i]).abs() < 1e-6);
            }
        }
    });
}

fn lamp_probe_shader(defines: &str, body: &str) -> String {
    let source = include_str!("../instanced.metal");
    let function = |signature: &str| {
        let src = [source, include_str!("../base.metal")]
            .into_iter()
            .find_map(|s| s.find(signature).map(|i| &s[i..]))
            .unwrap();
        &src[..src.find("\n}").unwrap() + 2]
    };
    let polar = source.lines().find(|s| s.starts_with("inline float2 polar(")).unwrap();
    format!(
        r#"#include <metal_stdlib>
using namespace metal;
{defines}
constant float PI_F=M_PI_F, INV_PI_F=M_1_PI_F, TAU_F=2.f*M_PI_F;
struct LampData {{float4 center,x,y,z,power;}};
struct SceneBuffers {{constant LampData *lights;}};
inline float avg3(float3 v){{return (v.x+v.y+v.z)/3.f;}}
inline float3 safe_normalize(float3 a){{return normalize(a);}}
inline bool reference_lamp(bool,bool,uint){{return false;}}
inline float restricted_probability(uint n){{return 1.f/n;}}
inline float light_importance(constant LampData &,float3,uint){{return 1.f;}}
inline float pair_balance(float p,float q){{return p*p/(p*p+q*q);}}
{polar}
{}
{};
{}
{}
{}
{}
{}
{}
{}
kernel void probe(constant LampData *l, device float4 *out, uint i [[thread_position_in_grid]]) {{
    {body}
}}"#,
        function("inline void make_frame("),
        function("struct SampledLamp{"),
        function("inline uint lamp_kind("),
        function("inline float draw_importance("),
        function("inline float2 lamp_add("),
        function("inline bool lamp_next("),
        function("inline SampledLamp draw_lamp("),
        function("inline float3 clipped("),
        function("inline float3 lamp_hits(")
    )
}

fn check_lamp_probe(shader: String, lights: &[[[f32; 4]; 5]], expected: &[[f32; 4]]) {
    autoreleasepool(|_| {
        let d = system_default_device().unwrap();
        let lib = d
            .newLibraryWithSource_options_error(&NSString::from_str(&shader), None)
            .unwrap();
        let kernel = lib.newFunctionWithName(&NSString::from_str("probe")).unwrap();
        let pipeline = d.newComputePipelineStateWithFunction_error(&kernel).unwrap();
        let lamp = buf_with(&d, lights).unwrap();
        let out = buf_with(&d, &vec![[0f32; 4]; expected.len()]).unwrap();
        let queue = d.newCommandQueue().unwrap();
        let cmd = queue.commandBuffer().unwrap();
        let enc = cmd.computeCommandEncoder().unwrap();
        enc.setComputePipelineState(&pipeline);
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&lamp), 0, 0);
            enc.setBuffer_offset_atIndex(Some(&out), 0, 1);
        }
        let size = MTLSize {
            width: expected.len(),
            height: 1,
            depth: 1,
        };
        enc.dispatchThreads_threadsPerThreadgroup(size, size);
        enc.endEncoding();
        let [start, end] = complete(&cmd).unwrap();
        eprintln!("lamp probe {:.3} ms", 1000. * (end - start));
        let values = unsafe { std::slice::from_raw_parts(out.contents().as_ptr().cast::<[f32; 4]>(), expected.len()) };
        for (v, e) in values.iter().flatten().zip(expected.iter().flatten()) {
            assert!((v - e).abs() < 1e-5, "{values:?}");
        }
    });
}

#[test]
#[ignore = "requires the local Metal queue"]
fn successive_area_hits_clamp_their_own_contributions() {
    let shader = lamp_probe_shader(
        "",
        r#"
    SceneBuffers b={l};
    float3 beta=i==2u?float3(.5f,1.f,1.f):float3(1.f);
    float3 value=lamp_hits(b,2u,2.f,0.f,float3(0,0,1),0.f,3.f,2u,0.f,false,0u,1u,beta,i==0u?0.f:2.f);
    out[i]=float4(value,0.f);"#,
    );
    // Two front-facing unit squares, intersected at distinct distances.
    let pi = std::f32::consts::PI;
    let lights = [(1., 9. * pi, 0.), (2., 0., 6. * pi)].map(|(z, red, green)| {
        [
            [0., 0., z, 0.],
            [1., 0., 0., 1.],
            [0., 1., 0., 1.],
            [0., 0., -1., 1.],
            [red, green, 0., 2.],
        ]
    });
    check_lamp_probe(
        shader,
        &lights,
        &[[9., 6., 0., 0.], [6., 6., 0., 0.], [4.5, 6., 0., 0.]],
    );
}

fn bounce_probe() -> String {
    // A single lamp with a bounce limit must enable the policy even when
    // BSDF sampling is enabled (bit 6 clear). Check this on device-less CI too.
    let mut lamp = [[0.; 4]; 6];
    lamp[4][3] = 62. + 128.;
    let defines = lamp_defines(&[lamp]);
    assert!(defines.contains("#define NB_LAMP_POLICY 1"));
    lamp_probe_shader(
        &defines,
        r#"
    SceneBuffers b={l+i};
    float3 u=float3(.5f), dir=float3(0,0,1);
    SampledLamp direct=draw_lamp(b,1u,0.f,u,false,0u,true,-1.f,0u);
    SampledLamp next=draw_lamp(b,1u,0.f,u,false,0u,true,-1.f,1u);
    float3 one=lamp_hits(b,1u,direct.total,0.f,dir,0.f,2.f,4u,0.f,false,0u,1u);
    float3 two=lamp_hits(b,1u,next.total,0.f,dir,0.f,2.f,4u,0.f,false,0u,2u);
    out[i]=float4(direct.le.x,one.x,next.le.x,two.x);"#,
    )
}

#[test]
fn lamp_bounce_probe_compiles() {
    let shader = bounce_probe();
    autoreleasepool(|_| {
        if let Some(d) = system_default_device() {
            let _library = d
                .newLibraryWithSource_options_error(&NSString::from_str(&shader), None)
                .unwrap();
        } else {
            eprintln!("No Metal device. Checked lamp policy specialization only.");
        }
    });
}

#[test]
#[ignore = "requires the local Metal queue"]
fn lamp_draws_and_mirror_hits_share_the_bounce_limit() {
    // Each thread sees a unit square at z = 1. Direct draws and mirror
    // hits have unit radiance unless their respective policies exclude them.
    let lights = [128., 256., 0., 64.].map(|policy| {
        [
            [0., 0., 1., 0.],
            [1., 0., 0., 1.],
            [0., 1., 0., 1.],
            [0., 0., -1., 1.],
            [std::f32::consts::PI, 0., 0., 62. + policy],
        ]
    });
    let expected = [
        [1., 1., 0., 0.], // max_bounces = 0
        [1.; 4],          // max_bounces = 1
        [1.; 4],          // no limit encoded
        [1., 0., 1., 0.], // BSDF sampling disabled
    ];
    check_lamp_probe(bounce_probe(), &lights, &expected);
}
