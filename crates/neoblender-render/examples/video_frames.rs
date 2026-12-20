//! Render stills for the video quality harness, reusing kernels but no frame history.
//! Usage: video_frames scene.nb width height spp first last stride seed out_dir [view] [exposure]
use neoblender_render::{render_pathtrace_gpu_only, PathTraceOptions, RenderDevice, ViewTransform};
use std::{path::Path, time::Instant};

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let num = |i: usize| args[i].parse::<u32>().unwrap();
    let out = Path::new(&args[9]);
    std::fs::create_dir_all(out).unwrap();
    let mut session = neoblender_dsl::SceneSession::new();
    session
        .eval_script(&std::fs::read_to_string(&args[1]).unwrap(), true)
        .unwrap();
    let scene = &session.scene;
    let opts = PathTraceOptions {
        width: num(2),
        height: num(3),
        samples: num(4),
        seed: u64::from(num(8)),
        denoise: std::env::var("DENOISE").as_deref() != Ok("0"),
        view: args
            .get(10)
            .map_or(ViewTransform::AgX, |s| ViewTransform::from_str_loose(s).unwrap()),
        exposure: args.get(11).map_or(0., |s| s.parse().unwrap()),
        device: RenderDevice::Gpu,
        ..Default::default()
    };
    // Optional full-budget resident comparison: fixed sample sequence, no
    // temporal reuse, no post-filter, same look and explicit OIDN as a still.
    let resident = std::env::var("RESIDENT").as_deref() == Ok("1");
    let mut sequence = resident.then(|| {
        assert_eq!(opts.seed, 42);
        let first = neoblender_kernel::evaluate_frame(scene, num(5) as f64);
        neoblender_render::AnimSequenceRenderer::new(scene, &first, num(2), num(3), num(4), opts.denoise, false)
            .with_display(opts.view, opts.exposure)
    });
    for index in (num(5)..=num(6)).step_by(num(7) as usize) {
        let frame = neoblender_kernel::evaluate_frame(scene, index as f64);
        let t = Instant::now();
        if let Some(r) = &mut sequence {
            let mut img = r.render_frame(scene, &frame, None, &[], 0);
            assert!(r.stats.used_gpu && r.stats.cpu_frames == 0 && r.stats.single_frame_gpu_frames == 0);
            if let Some(look) = &scene.environment.look {
                neoblender_render::apply_look(&mut img, look, opts.seed);
            }
            let ms = t.elapsed().as_secs_f64() * 1000.;
            img.save_png(&out.join(format!("{index:03}.png"))).unwrap();
            println!(
                "{}",
                serde_json::json!({"frame":index,"spp":opts.samples,"seed":42,"device":"metal",
                 "denoiser":r.stats.denoiser,"ms":ms,"resident":true})
            );
            continue;
        }
        // Only raw controls can be split without changing denoiser
        // support. Keep the full film dimensions and sampler coordinates.
        let (im, st) = if let Ok(rows) = std::env::var("NB_REFERENCE_ROWS") {
            use neoblender_render::{ImageBuffer, PixelRect};
            let rows: u32 = rows.parse().unwrap();
            assert!(rows > 0 && !opts.denoise);
            assert!(scene
                .environment
                .look
                .is_none_or(|look| look.halation == 0. && look.chromatic == 0.));
            let mut image = ImageBuffer::new(opts.width, opts.height, [0; 4]);
            let mut stats = None;
            let mut trace_ms = 0.;
            for y in (0..opts.height).step_by(rows as usize) {
                let rect = PixelRect {
                    x: 0,
                    y,
                    w: opts.width,
                    h: rows.min(opts.height - y),
                };
                let window = PathTraceOptions {
                    window: Some(rect),
                    ..opts.clone()
                };
                let (tile, st) = render_pathtrace_gpu_only(scene, &frame, &window).unwrap();
                assert_eq!((tile.width, tile.height), (rect.w, rect.h));
                assert_eq!(st.device, "metal");
                assert_eq!(st.denoiser, "none");
                let offset = (y * opts.width) as usize * 4;
                image.rgba[offset..offset + tile.rgba.len()].copy_from_slice(&tile.rgba);
                trace_ms += st.trace_ms;
                stats = Some(st);
            }
            let mut st = stats.unwrap();
            st.trace_ms = trace_ms;
            (image, st)
        } else {
            render_pathtrace_gpu_only(scene, &frame, &opts).unwrap()
        };
        let ms = t.elapsed().as_secs_f64() * 1e3;
        assert_eq!(st.device, "metal");
        im.save_png(&out.join(format!("{index:03}.png"))).unwrap();
        println!(
            "{}",
            serde_json::json!({"frame":index, "spp":opts.samples, "ms":ms, "trace":st.trace_ms,
           "denoise":st.denoise_ms, "denoiser":st.denoiser, "device":st.device,"seed":opts.seed})
        );
    }
}
