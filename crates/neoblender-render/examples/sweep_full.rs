//! Standalone measurement driver. Can be built in the unmodified baseline
//! render crate, using only its public interface. Input is analytic RGB gains.
use neoblender_render::{render_pathtrace_with_stats, PathTraceOptions, RenderDevice};
use serde_json::json;
use std::{collections::BTreeMap, path::Path, time::Instant};

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    if !(7..=8).contains(&args.len()) {
        return Err("usage: sweep_full scene.nb DIR W H SPP gains.jsonl [--reference|--warm]".into());
    }
    let out = Path::new(&args[2]);
    std::fs::create_dir_all(out)?;
    let reference = args.get(7).is_some_and(|s| s == "--reference");
    let warm = args.get(7).is_some_and(|s| s == "--warm");
    let input = std::fs::read_to_string(&args[6])?;
    let mut session = neoblender_dsl::SceneSession::new();
    session
        .eval_script(&std::fs::read_to_string(&args[1])?, true)
        .map_err(|e| format!("{e:?}"))?;
    let mut scene = session.scene;
    let ev = neoblender_kernel::evaluate_frame(&scene, scene.timeline.start_frame as f64);
    let opts = PathTraceOptions {
        width: args[3].parse()?,
        height: args[4].parse()?,
        samples: args[5].parse()?,
        seed: if reference { 117 } else { 42 },
        denoise: !reference,
        device: RenderDevice::Gpu,
        ..Default::default()
    };
    let lights = scene.lights.clone();
    if warm {
        let (_, stats) = render_pathtrace_with_stats(&scene, &ev, &opts);
        assert_eq!(stats.device, "metal");
    }
    let single = std::env::var("REF_INDEX")
        .ok()
        .map(|s| s.parse::<usize>())
        .transpose()?;
    assert!(single.is_none() || reference);
    let batch = Instant::now();
    for (i, line) in std::iter::once(r#"{"gains":{}}"#).chain(input.lines()).enumerate() {
        if single.is_some_and(|j| j != i) {
            continue;
        }
        let v = serde_json::from_str::<serde_json::Value>(line)?;
        let gains = serde_json::from_value::<BTreeMap<String, [f32; 3]>>(v["gains"].clone())?;
        assert!(gains.keys().all(|k| lights.iter().any(|l| *k == l.id)));
        for (light, original) in scene.lights.iter_mut().zip(&lights) {
            let rgb = gains.get(&light.id).copied().unwrap_or([1.; 3]);
            light.color = std::array::from_fn(|k| original.color[k] * rgb[k]);
        }
        let t = Instant::now();
        let (image, stats) = render_pathtrace_with_stats(&scene, &ev, &opts);
        let render = ms(t);
        assert_eq!(stats.device, "metal");
        let path = out.join(if i == 0 {
            "capture.png".into()
        } else {
            format!("edit_{}.png", i - 1)
        });
        let t = Instant::now();
        image.save_png(&path)?;
        let write = ms(t);
        println!(
            "{}",
            json!({"index":i,"device":stats.device,"render_ms":render,"write_ms":write,"path":path,
            "elapsed_ms":ms(batch),"spp":opts.samples,"denoiser":stats.denoiser})
        );
    }
    Ok(())
}
