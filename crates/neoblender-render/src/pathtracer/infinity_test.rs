//! End-to-end checks for the audit's clearChannel scene and a sun shadow.
//! Use the raw RGB AOV so the display transform cannot hide a zero channel.
use super::*;

#[test]
#[ignore = "run through bench/volume/v5/probe.py under the benchmark lock"]
fn infinite_render_probe() {
    let prefix = std::env::var("NB_DUMP_AOV").unwrap();
    let cpu = std::env::var("BENCH_DEVICE").as_deref() == Ok("cpu");
    let draw = |name: &str, sun: bool, local: bool, fog: f32, bounces: u32, sigma: [f32; 3]| {
        let mut session = neoblender_dsl::SceneSession::new();
        let z = if sun { 0 } else { 3 };
        let src = format!(
            r#"p=plane(16,16) | move(0,0,{z}) | mat("ceramic",color=#ffffff,roughness=0.5)
env("solid",strength=0,fog=1{})
cam("hero",pos=(0,-0.01,2),target=(0,0,0),lens=80)
{}"#,
            if local {
                ",fog_size=(10,10,1),fog_center=(0,0,1)"
            } else {
                ""
            },
            if sun {
                r#"light_sun("key",dir=(0,0,-1),energy=1,angle=0)"#
            } else {
                ""
            }
        );
        session.eval_script(&src, true).unwrap();
        let scene = &mut session.scene;
        scene.environment.fog_color = sigma;
        scene.environment.fog_density = fog;
        scene.environment.volume_bounces = bounces;
        if !sun {
            scene.environment.camera_background = Some([1.; 3]);
        }
        let ev = neoblender_kernel::evaluate_frame(scene, scene.timeline.start_frame as f64);
        let opts = PathTraceOptions {
            width: 24,
            height: 24,
            samples: if bounces > 0 { 96 } else { 16 },
            denoise: false,
            seed: 17431,
            device: if cpu { RenderDevice::Cpu } else { RenderDevice::Gpu },
            ..Default::default()
        };
        let (img, st) = if cpu {
            render_pathtrace_with_stats(scene, &ev, &opts)
        } else {
            render_pathtrace_gpu_only(scene, &ev, &opts).unwrap()
        };
        assert_eq!(st.device, if cpu { "cpu" } else { "metal" });
        img.save_png(std::path::Path::new(&format!("{prefix}-{name}.png")))
            .unwrap();
        let bytes = std::fs::read(format!("{prefix}.aov")).unwrap();
        assert_eq!(bytes.len(), 8 + 36 * 24 * 24);
        let mut mean = [0f64; 3];
        for (i, v) in bytes[8..8 + 12 * 24 * 24].chunks_exact(4).enumerate() {
            let x = f32::from_le_bytes(v.try_into().unwrap());
            assert!(x.is_finite());
            mean[i % 3] += x as f64;
        }
        let mean = mean.map(|x| x / 576.);
        println!("CHECK {name} {} {} {}", mean[0], mean[1], mean[2]);
        mean
    };
    let sigma = [0., 0.5, 1.];
    let a = draw("background", false, false, 1., 0, sigma);
    let b = draw("flight", false, false, 1., 1, sigma);
    let c = draw("sun", true, false, 1., 0, sigma);
    let d = draw("no_fog", true, false, 0., 0, sigma);
    let e = draw("local", false, true, 1., 0, sigma);
    let f = draw("opaque", false, false, 1., 0, [0.1; 3]);
    let g = draw("two_clear", false, false, 1., 0, [0., 1., 0.]);
    assert_eq!(a, [1., 0., 0.]);
    assert!((b[0] - 1.).abs() < 0.03 && b[1] == 0. && b[2] == 0.);
    assert!(d[0] > 0.05 && (c[0] / d[0] - 1.).abs() < 0.02 && c[1] == 0. && c[2] == 0.);
    assert_eq!(e[0], 1.);
    assert!(e[1] > 0.58 && e[1] < 0.61 && e[2] > 0.34 && e[2] < 0.37);
    assert_eq!(f, [0.; 3]);
    assert_eq!(g, [1., 0., 1.]);
}

/// Regression for the product clamp remaining inside the terminal medium
/// estimator after the physics profile disabled the shared accumulator clamp.
/// Use a high / low ratio to cancel NEE, reflection and survival weights.
#[test]
#[ignore = "run through bench/volume/v5/forward_profile.py"]
fn emitter_in_fog_respects_transport_preset() {
    let prefix = std::env::var("NB_DUMP_AOV").unwrap();
    let measure = |cpu: bool, fog: bool, energy: u32| {
        let mut session = neoblender_dsl::SceneSession::new();
        let fog_opts = if fog {
            ",fog=0.0001,fog_color=#ffffff,fog_size=(8,8,8),fog_center=(1.5,0,2)"
        } else {
            ""
        };
        let src = format!(
            r#"m1=plane(1.3,1.3) | rot(0,45,0) | mat("gold",color=#ffffff,roughness=0.001)
m2=plane(1.3,1.3) | rot(0,-45,0) | move(3,0,0) | mat("gold",color=#ffffff,roughness=0.001)
env("dark_studio",strength=0{fog_opts})
cam("hero",pos=(0,-0.01,4),target=(0,0,0),lens=240)
light_area("exit",pos=(3,0,2.25),target=(3,0,0),size=(1.5,1.5),energy={energy},color=#ffffff)"#
        );
        session.eval_script(&src, true).unwrap();
        let scene = &session.scene;
        let ev = neoblender_kernel::evaluate_frame(scene, scene.timeline.start_frame as f64);
        let opts = PathTraceOptions {
            width: 24,
            height: 24,
            samples: 32,
            denoise: false,
            seed: 1061,
            device: if cpu { RenderDevice::Cpu } else { RenderDevice::Gpu },
            ..Default::default()
        };
        let (_, stats) = if cpu {
            render_pathtrace_with_stats(scene, &ev, &opts)
        } else {
            render_pathtrace_gpu_only(scene, &ev, &opts).unwrap()
        };
        assert_eq!(stats.device, if cpu { "cpu" } else { "metal" });
        let bytes = std::fs::read(format!("{prefix}.aov")).unwrap();
        assert_eq!(bytes.len(), 8 + 36 * 24 * 24);
        let mut mean = 0.;
        for v in bytes[8..8 + 12 * 24 * 24].chunks_exact(4) {
            let x = f32::from_le_bytes(v.try_into().unwrap());
            assert!(x.is_finite());
            mean += x as f64;
        }
        mean / (24. * 24. * 3.)
    };
    let mut ok = true;
    for cpu in [true, false] {
        for fog in [false, true] {
            let low = measure(cpu, fog, 7);
            let high = measure(cpu, fog, 700);
            let ratio = high / low;
            println!("EMITTER {cpu} {fog} {low} {high} {ratio}");
            ok &= low > 0.1
                && if physics_unclamped() {
                    (ratio - 100.).abs() < 0.15
                } else {
                    ratio < 20.
                };
        }
    }
    assert!(ok, "forward emitter brightness does not follow transport preset");
}
