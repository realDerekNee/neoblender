// Repeated in-process path traces (steady state of a long-running neoblender mcp / neoblender serve process).
//   cargo run --release -p neoblender-cli --example warm_render -- <scene.nb> [spp] [runs] [auto|cpu|gpu] [W] [H]
//   env: PERSIST=1 (prepare_persistent, as the servers do), PAUSE_MS=<gap between renders>, SIZES=640x480,800x600, HB_DEBUG=1 (phase timings),
//        DENOISE=0 (no denoiser)
use std::time::Instant;
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = &args[1];
    let spp: u32 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(24);
    let n: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(8);
    let dev = neoblender_render::RenderDevice::parse(args.get(4).map(|s| s.as_str()).unwrap_or("auto")).unwrap();
    let w: u32 = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(640);
    let h: u32 = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(480);
    if std::env::var_os("PERSIST").is_some() {
        neoblender_render::prepare_persistent();
    }
    let src = std::fs::read_to_string(path).unwrap();
    let mut session = neoblender_dsl::SceneSession::new();
    session.eval_script(&src, true).unwrap();
    let ev = neoblender_kernel::evaluate_frame(&session.scene, session.scene.timeline.start_frame as f64);
    let sizes: Vec<(u32, u32)> = std::env::var("SIZES")
        .ok()
        .map(|v| {
            v.split(',')
                .map(|p| {
                    let mut it = p.split('x');
                    (it.next().unwrap().parse().unwrap(), it.next().unwrap().parse().unwrap())
                })
                .collect()
        })
        .unwrap_or(vec![(w, h)]);
    let mut tot = Vec::new();
    for i in 0..n {
        let (w, h) = sizes[i % sizes.len()];
        let denoise = std::env::var("DENOISE").map(|v| v != "0").unwrap_or(true);
        let opts = neoblender_render::PathTraceOptions {
            width: w,
            height: h,
            samples: spp,
            device: dev,
            denoise,
            ..Default::default()
        };
        let t = Instant::now();
        let (_img, st) = neoblender_render::render_pathtrace_with_stats(&session.scene, &ev, &opts);
        let ms = t.elapsed().as_secs_f64() * 1e3;
        println!(
            "run {i} {w}x{h}: total {ms:.1} ms  trace {:.1} ms on {}  denoise {:.1} ms via {}",
            st.trace_ms, st.device, st.denoise_ms, st.denoiser
        );
        if i > 0 {
            tot.push(ms);
        }
        if let Ok(v) = std::env::var("PAUSE_MS") {
            std::thread::sleep(std::time::Duration::from_millis(v.parse().unwrap()));
        }
    }
    tot.sort_by(|a, b| a.partial_cmp(b).unwrap());
    if !tot.is_empty() {
        println!("median warm total {:.1} ms", tot[tot.len() / 2]);
    }
}
