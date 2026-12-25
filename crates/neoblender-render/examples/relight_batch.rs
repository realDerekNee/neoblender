//! One still, many edits. Supply one JSON object per line on stdin or in a file.
//! Each response gives the PNG filename and elapsed time for that edit. The
//! optional --check renders a fresh analytic-light reference at the same spp.
use neoblender_render::{
    parse_light_gains, render_hdr, render_pathtrace_with_stats, PathTraceOptions, RenderDevice, ViewTransform,
};
use serde_json::{json, Value};
use std::{
    io::{self, BufRead, Write},
    path::Path,
    time::Instant,
};
fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() < 6 {
        return Err("usage: relight_batch scene.nb DIR W H SPP [edits.jsonl|-] [--check|--warm|--reference]".into());
    }
    let out = Path::new(&args[2]);
    std::fs::create_dir_all(out)?;
    let check = args.get(7).is_some_and(|v| v == "--check");
    // A high-spp correctness reference needs a single fresh trace per edit.
    let reference = args.get(7).is_some_and(|v| v == "--reference");
    let reader: Box<dyn BufRead> = match args.get(6).map(String::as_str) {
        None | Some("-") => Box::new(io::stdin().lock()),
        Some(p) => Box::new(io::BufReader::new(std::fs::File::open(p)?)),
    };
    let t = Instant::now();
    let mut session = neoblender_dsl::SceneSession::new();
    session
        .eval_script(&std::fs::read_to_string(&args[1])?, true)
        .map_err(|e| format!("{e:?}"))?;
    let scene = &session.scene;
    let ev = neoblender_kernel::evaluate_frame(scene, scene.timeline.start_frame as f64);
    let opts = PathTraceOptions {
        width: args[3].parse()?,
        height: args[4].parse()?,
        samples: args[5].parse()?,
        seed: std::env::var("SEED").map_or(Ok(42), |v| v.parse())?,
        denoise: std::env::var("DENOISE").as_deref() != Ok("0"),
        device: RenderDevice::Auto,
        ..Default::default()
    };
    let eval_ms = ms(t);
    if args.get(7).is_some_and(|v| v == "--warm") {
        let warm = render_hdr(scene, &ev, &opts)?;
        let _ = warm.display(&warm.beauty, scene, opts.view, opts.exposure)?;
    }
    let batch = Instant::now();
    let t = Instant::now();
    let frame = render_hdr(scene, &ev, &opts)?;
    let first = frame.display(&frame.beauty, scene, opts.view, opts.exposure)?;
    let first_ms = ms(t);
    let write_start = Instant::now();
    first.save_png(&out.join("capture.png"))?;
    let write_ms = ms(write_start);
    let exr = if std::env::var("NB_WRITE_EXR").as_deref() == Ok("1") {
        let path = out.join("capture.exr");
        let write = Instant::now();
        frame.write_exr(io::BufWriter::new(std::fs::File::create(&path)?))?;
        Some(json!({"path":path,"write_ms":ms(write)}))
    } else {
        None
    };
    // Discard one warm-up in both paths, measure one complete capture.
    let mut warm = 0.;
    let mut full = 0.;
    let frame = if check {
        let (_, s) = render_pathtrace_with_stats(scene, &ev, &opts);
        assert_eq!(s.device, frame.stats.device);
        let t = Instant::now();
        let _ = render_pathtrace_with_stats(scene, &ev, &opts);
        full = ms(t);
        let t = Instant::now();
        let f = render_hdr(scene, &ev, &opts)?;
        let _ = f.display(&f.beauty, scene, opts.view, opts.exposure)?;
        warm = ms(t);
        f
    } else {
        frame
    };
    println!(
        "{}",
        json!({"device":frame.stats.device,"eval_ms":eval_ms,"first_ms":first_ms,
        "denoiser":frame.stats.denoiser,"denoise_ms":frame.stats.denoise_ms,"trace_ms":frame.stats.trace_ms,
        "exr":exr,"write_ms":write_ms,"capture_ms":warm,"full_ms":full,"groups":frame.groups.keys().collect::<Vec<_>>(),"spp":opts.samples,"path":out.join("capture.png")})
    );
    io::stdout().flush()?;
    for (i, line) in reader.lines().enumerate() {
        let line = line?;
        let process = || -> Result<Value, Box<dyn std::error::Error>> {
            let msg: Value = serde_json::from_str(&line)?;
            let map = msg.as_object().ok_or("expected a JSON object")?;
            if map
                .keys()
                .any(|k| !matches!(k.as_str(), "gains" | "view" | "exposure" | "quality"))
            {
                return Err("unknown edit field".into());
            }
            let gains = map.get("gains").map(parse_light_gains).transpose()?.unwrap_or_default();
            let quality = map
                .get("quality")
                .map(|v| v.as_bool().ok_or("quality must be a boolean"))
                .transpose()?
                .unwrap_or(false);
            let view = match map.get("view") {
                None => opts.view,
                Some(v) => {
                    ViewTransform::from_str_loose(v.as_str().ok_or("view must be a string")?).ok_or("unknown view")?
                }
            };
            let exposure = match map.get("exposure") {
                None => opts.exposure,
                Some(v) => v.as_f64().ok_or("exposure must be a number")? as f32,
            };
            if (check || reference) && gains.keys().any(|k| !scene.lights.iter().any(|l| l.id == *k)) {
                return Err("--check requires analytic lights".into());
            }
            let t = Instant::now();
            let (hdr, stats) = if quality {
                frame.relight_quality(&gains)?
            } else {
                frame.relight(&gains)?
            };
            let image = frame.display(&hdr, scene, view, exposure)?;
            let duration = ms(t);
            let path = out.join(format!("edit_{i}.png"));
            image.save_png(&path)?;
            let write_ms = ms(t) - duration;
            let mut fresh_ms = None;
            if check || reference {
                let mut edited = scene.clone();
                for l in &mut edited.lights {
                    if let Some(rgb) = gains.get(&l.id) {
                        for (ch, g) in l.color.iter_mut().zip(rgb) {
                            *ch *= *g;
                        }
                    }
                }
                let t = Instant::now();
                let (fresh, st) = render_pathtrace_with_stats(
                    &edited,
                    &ev,
                    &PathTraceOptions {
                        view,
                        exposure,
                        ..opts.clone()
                    },
                );
                fresh_ms = Some(ms(t));
                assert_eq!(st.device, frame.stats.device);
                fresh.save_png(&out.join(format!("full_{i}.png")))?;
            }
            Ok(
                json!({"index":i,"elapsed_ms":ms(batch),"path":path,"edit_ms":duration,"write_ms":write_ms,"fresh_ms":fresh_ms,"denoiser":stats.denoiser,"denoise_ms":stats.denoise_ms,"trace_ms":stats.trace_ms}),
            )
        };
        match process() {
            Ok(msg) => println!("{msg}"),
            Err(e) if !check => println!("{}", json!({"index":i,"error":e.to_string()})),
            Err(e) => return Err(e),
        }
        io::stdout().flush()?;
    }
    Ok(())
}
