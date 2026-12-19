//! cargo run --release -p neoblender-render --example lightmix -- scene.nb out 640 360 16 3
//! Compare one linear relight to a fresh render. Timing ends at display bytes, excluding PNG I/O.
use neoblender_render::{render_hdr, render_pathtrace_with_stats, PathTraceOptions, RenderDevice};
use std::{collections::BTreeMap, path::Path, time::Instant};

fn ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.
}
fn main() {
    let args: Vec<_> = std::env::args().collect();
    let out = Path::new(&args[2]);
    std::fs::create_dir_all(out).unwrap();
    let mut session = neoblender_dsl::SceneSession::new();
    session
        .eval_script(&std::fs::read_to_string(&args[1]).unwrap(), true)
        .unwrap();
    let scene = &session.scene;
    let ev = neoblender_kernel::evaluate_frame(scene, scene.timeline.start_frame as f64);
    let opts = PathTraceOptions {
        width: args[3].parse().unwrap(),
        height: args[4].parse().unwrap(),
        samples: args[5].parse().unwrap(),
        device: RenderDevice::Gpu,
        seed: 42,
        denoise: std::env::var("DENOISE").map_or(true, |s| s != "0"),
        ..Default::default()
    };
    let repeats = args[6].parse::<usize>().unwrap().max(1);
    let gains: BTreeMap<String, [f32; 3]> = if let Some(json) = args.get(7) {
        serde_json::from_str(json).unwrap()
    } else {
        scene
            .lights
            .iter()
            .take(2)
            .zip([[0.22, 0.55, 1.45], [1.6, 0.28, 0.085]])
            .map(|(l, g)| (l.id.clone(), g))
            .collect()
    };
    let mut edited = scene.clone();
    for light in &mut edited.lights {
        if let Some(g) = gains.get(&light.id) {
            for (v, x) in light.color.iter_mut().zip(g) {
                *v *= x;
            }
        }
    }
    assert!(
        gains.keys().all(|k| scene.lights.iter().any(|l| l.id == *k)),
        "the reference edit requires analytic lights"
    );
    let editonly = std::env::var_os("REFERENCE").is_some();
    if editonly {
        let mut opts = opts.clone();
        opts.seed = std::env::var("SEED").ok().map(|s| s.parse().unwrap()).unwrap_or(117);
        opts.denoise = false;
        let (im, st) = render_pathtrace_with_stats(&edited, &ev, &opts);
        assert_eq!(st.device, "metal");
        let path = out.join("reference.png");
        im.save_png(&path).unwrap();
        println!(
            "{}",
            serde_json::json!({"device": st.device,"spp":opts.samples,"seed":opts.seed,"png":path})
        );
        return;
    }
    let mut capture = vec![];
    let mut change = vec![];
    let mut original = vec![];
    let mut fresh = vec![];
    let mut display = vec![];
    let mut residual = 0f32;
    let mut den = vec![];
    for i in 0..=repeats {
        let start = Instant::now();
        let frame = render_hdr(scene, &ev, &opts).expect("HDR capture");
        let base = frame.display(&frame.beauty, scene, opts.view, opts.exposure).unwrap();
        capture.push(ms(start));
        let start = Instant::now();
        let (mixed, stats) = frame.relight(&gains).unwrap();
        let relit = frame.display(&mixed, scene, opts.view, opts.exposure).unwrap();
        change.push(ms(start));
        let start = Instant::now();
        let grade = frame.display(&mixed, scene, opts.view, opts.exposure - 0.5).unwrap();
        display.push(ms(start));
        let start = Instant::now();
        let (before, st) = render_pathtrace_with_stats(scene, &ev, &opts);
        original.push(ms(start));
        assert_eq!(st.device, "metal");
        let start = Instant::now();
        let (after, st) = render_pathtrace_with_stats(&edited, &ev, &opts);
        fresh.push(ms(start));
        assert_eq!(st.device, "metal");
        den.push((stats.denoiser, stats.denoise_ms, st.denoiser, st.denoise_ms));
        if i == repeats {
            for (idx, px) in frame.raw.iter().enumerate() {
                for (c, x) in px.iter().enumerate() {
                    let sum = frame.groups.values().map(|l| l[idx][c]).sum::<f32>();
                    assert!(x.is_finite() && sum.is_finite());
                    residual = residual.max((x - sum).abs() / (1. + x.abs()));
                }
            }
            assert!(residual < 0.0001, "group conservation failed {residual}");
            for (name, img) in [
                ("base", base),
                ("mixed", relit),
                ("grade", grade),
                ("original", before),
                ("fresh", after),
            ] {
                img.save_png(&out.join(format!("{name}.png"))).unwrap();
            }
            for (j, layer) in frame.groups.values().enumerate() {
                frame
                    .display(layer, scene, opts.view, opts.exposure)
                    .unwrap()
                    .save_png(&out.join(format!("group_{j}.png")))
                    .unwrap();
            }
            println!(
                "{}",
                serde_json::json!({"groups":frame.groups.keys().collect::<Vec<_>>(),"scene":args[1],"spp":opts.samples,"width":opts.width,"height":opts.height,"capture_ms":capture,"edit_ms":change,"display_ms":display,"original_ms":original,"fresh_ms":fresh,"gains":gains,"max_error":residual,"denoisers":den})
            );
        }
    }
}
