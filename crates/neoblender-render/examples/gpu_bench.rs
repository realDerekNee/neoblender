// In-process GPU path-trace benchmark used by bench/nvidia_vs_cycles.py (steady state of a long-running process,
// like `neoblender serve` / `neoblender mcp`).
//
//   still: cargo run --release -p neoblender-render --features cuda --example gpu_bench -- still <scene.nb> <W> <H> <spp,spp,...> <runs> <out_dir>
//          Renders the first timeline frame `runs` times per sample count (first run = cold for this size), writes
//          <out_dir>/<stem>_<spp>spp.png and prints one JSON line per sample count.
//   anim:  cargo run --release -p neoblender-render --features cuda --example gpu_bench -- anim <scene.nb> <W> <H> <spp> <out_dir> [every]
//          Renders the whole timeline through the incremental animation renderer (scene resident on the GPU,
//          acceleration-structure refits, temporal stability), writes every `every`-th frame as PNG and prints JSON.
//
// Env: DENOISE=0 disables the denoiser; BENCH_DEVICE=cpu|gpu (default gpu); SEED (default 42);
// HB_DEVICE / HB_DENOISER / HB_DEBUG / NB_ADAPTIVE as for the CLI.
use std::path::Path;
use std::time::Instant;

fn median(mut v: Vec<f64>) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).map(String::as_str).unwrap_or("still");
    // Pure host inspection. Never create a scene, queue, device or pipeline.
    if mode == "still-build-info" {
        println!("{}", option_env!("NEOBLENDER_STILL_LOCAL").unwrap_or("unverified"));
        return;
    }
    let path = &args[2];
    let w: u32 = args[3].parse().unwrap();
    let h: u32 = args[4].parse().unwrap();
    let denoise = std::env::var("DENOISE").map(|v| v != "0").unwrap_or(true);
    // BENCH_DEVICE=cpu traces on the CPU (diagnostics); SEED changes the sample sequence (independent references).
    let device = std::env::var("BENCH_DEVICE")
        .ok()
        .and_then(|d| neoblender_render::RenderDevice::parse(&d))
        .unwrap_or(neoblender_render::RenderDevice::Gpu);
    let seed: u64 = std::env::var("SEED").ok().and_then(|v| v.parse().ok()).unwrap_or(42);
    let stem = Path::new(path).file_stem().unwrap().to_string_lossy().to_string();
    let t_eval = Instant::now();
    let src = std::fs::read_to_string(path).unwrap();
    let mut session = neoblender_dsl::SceneSession::new();
    session.eval_script(&src, true).unwrap();
    // The benchmark DSL carries geometry. Attach the original .blend
    // integrator settings separately, including explicit zero limits.
    if let Ok(raw) = std::env::var("NB_BENCH_CYCLES") {
        let cycles: neoblender_ir::CyclesSettings = serde_json::from_str(&raw).expect("expected Cycles settings JSON");
        session.scene.cycles = Some(cycles);
        eprintln!("bench-cycles: {}", serde_json::to_string(&cycles).unwrap());
    }
    let eval_ms = t_eval.elapsed().as_secs_f64() * 1e3;
    let scene = &session.scene;
    neoblender_render::prepare_persistent();
    match mode {
        "still" => {
            let spps: Vec<u32> = args[5].split(',').map(|s| s.parse().unwrap()).collect();
            let runs: usize = args[6].parse().unwrap();
            let out = Path::new(&args[7]);
            std::fs::create_dir_all(out).unwrap();
            let frame = match std::env::var("BENCH_FRAME") {
                Ok(s) => s.parse::<f64>().expect("BENCH_FRAME must be a finite frame number"),
                Err(_) => match std::env::var("NB_BENCH_FRAME") {
                    Ok(v) => {
                        let frame: i64 = v.parse().expect("integer frame");
                        assert!((scene.timeline.start_frame as i64..=scene.timeline.end_frame as i64).contains(&frame));
                        frame as f64
                    }
                    Err(_) => scene.timeline.start_frame as f64,
                },
            };
            assert!(frame.is_finite(), "BENCH_FRAME must be finite");
            let ev = neoblender_kernel::evaluate_frame(scene, frame);
            for spp in spps {
                let opts = neoblender_render::PathTraceOptions {
                    width: w,
                    height: h,
                    samples: spp,
                    glass_samples: std::env::var("BENCH_GLASS_SPP")
                        .map(|s| s.parse().expect("BENCH_GLASS_SPP must be a nonnegative integer"))
                        .unwrap_or(0),
                    denoise,
                    device,
                    seed,
                    ..Default::default()
                };
                let mut times = Vec::new();
                let mut trace = Vec::new();
                let mut den = Vec::new();
                let mut first = 0.0;
                let mut first_trace = 0.0;
                let mut first_den = 0.0;
                let mut img = None;
                let mut stats = None;
                #[cfg(feature = "bench-linear")]
                let capture = std::env::var("NB_BENCH_LINEAR").as_deref() == Ok("1");
                for i in 0..runs.max(1) {
                    #[cfg(feature = "bench-linear")]
                    if capture && i + 1 == runs.max(1) {
                        neoblender_render::pathtracer::arm_linear_capture();
                    }
                    let t = Instant::now();
                    let (im, st) = if device == neoblender_render::RenderDevice::Gpu
                        && (std::env::var("BENCH_REQUIRE_GPU").as_deref() == Ok("1")
                            || (cfg!(target_os = "macos") && spp >= 1024 && neoblender_render::renderer_core_enabled()))
                    {
                        neoblender_render::render_pathtrace_gpu_only(scene, &ev, &opts).unwrap_or_else(|e| {
                            eprintln!("GPU benchmark failed before CPU fallback ({e})");
                            std::process::exit(1);
                        })
                    } else {
                        neoblender_render::render_pathtrace_with_stats(scene, &ev, &opts)
                    };
                    let ms = t.elapsed().as_secs_f64() * 1e3;
                    if i == 0 {
                        first = ms;
                        first_trace = st.trace_ms;
                        first_den = st.denoise_ms;
                    } else {
                        times.push(ms);
                        trace.push(st.trace_ms);
                        den.push(st.denoise_ms);
                    }
                    img = Some(im);
                    stats = Some(st);
                }
                #[cfg(feature = "bench-linear")]
                if capture {
                    let rgb = neoblender_render::pathtracer::take_linear_capture().expect("missing final linear frame");
                    assert_eq!(rgb.len(), w as usize * h as usize);
                    let bytes: Vec<u8> = rgb.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
                    std::fs::write(out.join(format!("{stem}_{spp}spp.f32")), bytes).unwrap();
                    eprintln!(
                        "BENCH_HOT {}",
                        serde_json::json!({"ms":times,"trace":trace,"denoise":den,"seed":seed,"cap":spp})
                    );
                }
                let st = stats.unwrap();
                let png = out.join(format!("{stem}_{spp}spp.png"));
                img.unwrap().save_png(&png).unwrap();
                println!(
                    "{}",
                    serde_json::json!({
                        "mode": "still", "scene": stem, "frame": frame, "glass_samples": opts.glass_samples, "w": w, "h": h, "spp": spp, "denoise": denoise,
                        "device": st.device, "denoiser": st.denoiser, "first_ms": first,
                        "first_trace_ms": first_trace, "first_denoise_ms": first_den,
                        "warm_ms": median(times), "trace_ms": median(trace), "denoise_ms": median(den),
                        "eval_ms": eval_ms, "png": png.to_string_lossy(),
                    })
                );
            }
        }
        "anim" => {
            let spp: u32 = args[5].parse().unwrap();
            let out = Path::new(&args[6]);
            let every: usize = args.get(7).and_then(|s| s.parse().ok()).unwrap_or(10);
            std::fs::create_dir_all(out).unwrap();
            let (s, e) = (scene.timeline.start_frame, scene.timeline.end_frame);
            // ONLY_EVERY=1: render just the frames that are written (references).
            let only = std::env::var("ONLY_EVERY").map(|v| v == "1").unwrap_or(false);
            let nums: Vec<u32> = (s..=e).filter(|f| !only || (f - s) as usize % every == 0).collect();
            let frames: Vec<_> = nums
                .iter()
                .map(|&f| neoblender_kernel::evaluate_frame(scene, f as f64))
                .collect();
            let temporal = std::env::var("TEMPORAL").map(|v| v != "0").unwrap_or(true);
            let t0 = Instant::now();
            let mut r = neoblender_render::AnimSequenceRenderer::new(scene, &frames[0], w, h, spp, denoise, temporal);
            let setup_ms = t0.elapsed().as_secs_f64() * 1e3;
            let mut per = Vec::new();
            let mut imgs = Vec::new();
            let t1 = Instant::now();
            for (i, fr) in frames.iter().enumerate() {
                let t = Instant::now();
                let img = r.render_frame(scene, fr, None, &[], i);
                per.push(t.elapsed().as_secs_f64() * 1e3);
                if (nums[i] - s) as usize % every == 0 {
                    imgs.push((nums[i], img));
                }
            }
            let total_ms = t1.elapsed().as_secs_f64() * 1e3;
            for (f, img) in imgs {
                img.save_png(&out.join(format!("{stem}_f{f:03}.png"))).unwrap();
            }
            let st = &r.stats;
            println!(
                "{}",
                serde_json::json!({
                    "mode": "anim", "scene": stem, "w": w, "h": h, "spp": spp, "denoise": denoise,
                    "frames": frames.len(), "used_gpu": st.used_gpu, "setup_ms": setup_ms,
                    "total_ms": total_ms, "per_frame_median_ms": median(per.clone()),
                    "per_frame_first_ms": per.first().copied().unwrap_or(0.0),
                    "refits": st.refits, "builds": st.builds, "refit_gpu_ms": st.refit_gpu_ms,
                    "trace_gpu_ms": st.trace_gpu_ms, "denoise_gpu_ms": st.denoise_gpu_ms,
                    "temporal_ms": st.temporal_ms, "update_ms": st.update_ms, "eval_ms": eval_ms,
                })
            );
        }
        _ => panic!("mode must be still|anim"),
    }
}
