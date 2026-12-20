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
            denoise: std::env::var_os("NB_PROBE_PLAIN").is_none(),
            ..Default::default()
        };
        let (im, st) = render_pathtrace_gpu_only(scene, &ev, &opts).unwrap();
        assert_eq!(st.device, "metal");
        if opts.denoise {
            assert!(st.denoiser.starts_with("oidn-quality"));
        } else {
            assert_eq!(st.denoiser, "none");
        }
        im.save_png(std::path::Path::new(&format!("{}.png", a[1]))).unwrap();
        for suffix in [
            "aov",
            "clean",
            "samples",
            "moment",
            "raw.png",
            "oidn.png",
            "final",
            "raw.means",
            "oidn.means",
            "final.means",
        ] {
            let f = format!("{prefix}.{suffix}");
            if std::path::Path::new(&f).exists()
                || (std::env::var_os("NB_PROBE_REGIONS").is_none()
                    && (suffix == "aov" || (opts.denoise && suffix == "clean")))
            {
                std::fs::rename(f, format!("{}.{suffix}", a[1])).unwrap();
            }
        }
        println!("PROBE {} {} {}", a[1], st.trace_ms, st.denoise_ms);
    }
}

/// Optional low-disk diagnostics. A caller-supplied list of rectangles
/// affects only readback, never the sampler, guides, or color transform.
pub(super) fn means(prefix: &str, stage: &str, width: u32, color: &[[f32; 3]]) -> bool {
    let Ok(file) = std::env::var("NB_PROBE_REGIONS") else {
        return false;
    };
    let mut out = String::new();
    let stride = width as usize;
    for line in std::fs::read_to_string(file).unwrap().lines() {
        let mut cols = line.split_whitespace();
        let name = cols.next().unwrap();
        let [x, y, w, h]: [usize; 4] = std::array::from_fn(|_| cols.next().unwrap().parse().unwrap());
        assert!(w > 0 && h > 0 && x + w <= stride && (y + h) * stride <= color.len());
        let mut sum = [0.0_f64; 3];
        for row in y..y + h {
            let off = row * stride + x;
            for rgb in &color[off..off + w] {
                for c in 0..3 {
                    sum[c] += f64::from(rgb[c]);
                }
            }
        }
        let [r, g, b] = sum.map(|v| v / (w * h) as f64);
        out.push_str(&format!("{name} {r} {g} {b}\n"));
    }
    std::fs::write(format!("{prefix}.{stage}.means"), out).unwrap();
    true
}
