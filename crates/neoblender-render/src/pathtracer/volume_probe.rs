//! Development only. Never use instrumented times for the performance table.
use super::*;

#[test]
#[ignore = "requires the volume render fixtures and a local GPU lease"]
fn volume_probe() {
    let prefix = std::env::var("NB_DUMP_AOV").unwrap();
    let manifest = std::fs::read_to_string(std::env::var("NB_VOLUME_PROBE").unwrap()).unwrap();
    let transport = std::env::var_os("NB_PROBE_CYCLES_JSON").map(|path| {
        let fragment: serde_json::Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        serde_json::from_value::<neoblender_ir::CyclesSettings>(fragment["cycles"].clone()).unwrap()
    });
    prepare_persistent();
    for line in manifest.lines() {
        let a: Vec<_> = line.split_whitespace().collect();
        let mut session = neoblender_dsl::SceneSession::new();
        session
            .eval_script(&std::fs::read_to_string(a[0]).unwrap(), true)
            .unwrap();
        if let Some(settings) = transport {
            session.scene.cycles = Some(settings);
        }
        let scene = &session.scene;
        let ev = neoblender_kernel::evaluate_frame(scene, scene.timeline.start_frame as f64);
        let window = (a.len() == 8).then(|| PixelRect {
            x: a[4].parse().unwrap(),
            y: a[5].parse().unwrap(),
            w: a[6].parse().unwrap(),
            h: a[7].parse().unwrap(),
        });
        let opts = PathTraceOptions {
            width: 1920,
            height: 1080,
            window,
            samples: a[2].parse().unwrap(),
            seed: a[3].parse().unwrap(),
            device: RenderDevice::Gpu,
            denoise: true,
            ..Default::default()
        };
        let (im, st) = render_pathtrace_gpu_only(scene, &ev, &opts).unwrap();
        assert_eq!(st.device, "metal");
        assert!(st.denoiser.starts_with("oidn-quality"));
        im.save_png(std::path::Path::new(&format!("{}.png", a[1]))).unwrap();
        for suffix in ["aov", "clean", "samples", "moment"] {
            let f = format!("{prefix}.{suffix}");
            if matches!(suffix, "aov" | "clean") || std::path::Path::new(&f).exists() {
                std::fs::rename(f, format!("{}.{suffix}", a[1])).unwrap();
            }
        }
        println!("PROBE {} {} {}", a[1], st.trace_ms, st.denoise_ms);
    }
}
