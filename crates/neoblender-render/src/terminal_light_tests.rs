//! Counterexample from volume-light 3d6d358. Use an independent process
//! for each transport preset. The weak and strong lights have a 100:1
//! ratio. Keep the terminal transmittance even when bypassing the cap.
use super::*;

#[test]
#[ignore = "set NB_DUMP_AOV to a private output prefix; optionally set NB_FOG_TEST_METAL=1 under a GPU lease"]
fn terminal_light_follows_clamp_preset() {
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
        let (_, stats) = render_pathtrace_with_stats(scene, &ev, &opts);
        assert_eq!(stats.device, if cpu { "cpu" } else { "metal" });
        let path = format!("{prefix}.aov");
        let bytes = std::fs::read(&path).unwrap();
        std::fs::remove_file(path).unwrap();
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
    for cpu in [std::env::var("NB_FOG_TEST_METAL").as_deref() != Ok("1")] {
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
