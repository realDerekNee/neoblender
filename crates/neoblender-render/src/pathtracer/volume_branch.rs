//! Camera branch diagnostics for small film windows.
use super::*;

/// A CPU-only film window. Drop the denoiser, preserve pixel and sampler
/// coordinates, and check radiance conservation across camera branches.
#[test]
#[ignore = "requires a diagnostic manifest, NB_GLASS_SPLIT and NB_DUMP_AOV"]
fn volume_branch_window() {
    let file = std::env::var("NB_BRANCH_WINDOWS").unwrap();
    let rgb = format!("{}.aov", std::env::var("NB_DUMP_AOV").unwrap());
    let split = format!("{}.glass.aov", std::env::var("NB_GLASS_SPLIT").unwrap());
    for line in std::fs::read_to_string(file).unwrap().lines() {
        let a: Vec<_> = line.split_whitespace().collect();
        let mut session = neoblender_dsl::SceneSession::new();
        session
            .eval_script(&std::fs::read_to_string(a[0]).unwrap(), true)
            .unwrap();
        if let Some(path) = std::env::var_os("NB_PROBE_CYCLES_JSON") {
            let data: serde_json::Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
            session.scene.cycles = Some(serde_json::from_value(data["cycles"].clone()).unwrap());
        }
        let scene = &session.scene;
        let ev = neoblender_kernel::evaluate_frame(scene, scene.timeline.start_frame as f64);
        let rect = PixelRect {
            x: a[4].parse().unwrap(),
            y: a[5].parse().unwrap(),
            w: a[6].parse().unwrap(),
            h: a[7].parse().unwrap(),
        };
        let opts = PathTraceOptions {
            width: 1920,
            height: 1080,
            window: Some(rect),
            samples: a[2].parse().unwrap(),
            seed: a[3].parse().unwrap(),
            device: RenderDevice::Cpu,
            denoise: false,
            ..Default::default()
        };
        let (_, stats) = render_pathtrace_with_stats(scene, &ev, &opts);
        assert_eq!(stats.device, "cpu");
        let raw = std::fs::read(&rgb).unwrap();
        let passes = std::fs::read(&split).unwrap();
        let n = (rect.w * rect.h) as usize;
        assert_eq!(raw.len(), 8 + n * 36);
        assert_eq!(passes.len(), 20 + n * 132);
        let get = |bytes: &[u8], k: usize| f32::from_le_bytes(bytes[k..k + 4].try_into().unwrap());
        for i in 0..n {
            for c in 0..3 {
                let l = get(&raw, 8 + 12 * i + 4 * c);
                let sum: f32 = (0..3).map(|k| get(&passes, 20 + 132 * i + 44 * k + 4 * c)).sum();
                assert!((l - sum).abs() <= 2.0e-5_f32 * (1.0 + l.abs()), "{l} {sum}");
            }
        }
        std::fs::rename(&rgb, format!("{}.aov", a[1])).unwrap();
        std::fs::rename(&split, format!("{}.glass.aov", a[1])).unwrap();
        println!("BRANCH {} {}", a[1], opts.samples);
    }
}
