//! See bench/huge/run.py for the guarded launcher.
#[cfg(target_os = "macos")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use neoblender_render::{
        huge::Renderer,
        tonemap::{agx_is_exact, display_rgba8, ViewTransform},
        ImageBuffer,
    };
    use rayon::prelude::*;
    use serde::Deserialize;
    use serde_json::json;
    use std::{path::PathBuf, time::Instant};

    #[derive(Deserialize)]
    struct Job {
        scene: String,
        #[serde(default)]
        filtered: bool,
        dest: PathBuf,
        w: u32,
        h: u32,
        sweep: Vec<(u32, u32, usize)>,
    }
    let job: Job = serde_json::from_str(&std::env::args().nth(1).ok_or("pass job JSON")?)?;
    let start = Instant::now();
    let mut renderer = Renderer::load(&PathBuf::from("target/huge").join(job.scene), job.w, job.h)?;
    let prep_ms = start.elapsed().as_secs_f64() * 1000.;
    let mut rows = Vec::new();
    let mut trace = Vec::new();
    for (samples, seed, runs) in job.sweep {
        let mut times = Vec::new();
        let mut rgb = Vec::new();
        for _ in 0..runs {
            let t = Instant::now();
            let pixels = if job.filtered && samples <= 64 {
                renderer.render_filtered(samples, seed)?
            } else {
                renderer.render(samples, seed)?
            };
            times.push(t.elapsed().as_secs_f64() * 1000.);
            trace.push(renderer.trace_ms);
            rgb = pixels;
        }
        if rgb.is_empty() || rgb.iter().flatten().any(|v| !v.is_finite()) {
            return Err("invalid RGB".into());
        }
        let mut image = ImageBuffer::new(job.w, job.h, [0; 4]);
        if !agx_is_exact() {
            return Err("Blender AgX LUT not found".into());
        }
        image
            .rgba
            .par_chunks_mut(4)
            .zip(rgb.par_iter())
            .for_each(|(p, v)| p.copy_from_slice(&display_rgba8(*v, ViewTransform::AgX, 0.)));
        image.save_png(&job.dest.join(format!("n{samples}-{seed}.png")))?;
        rows.push(json!({"samples":samples,"seed":seed,"ms":times,"filtered":job.filtered && samples<=64}));
    }
    println!(
        "RESULT {}",
        json!({"rows":rows,"precompiled":renderer.precompiled,"metal":renderer.peak_metal,"prep_ms":prep_ms,
        "intervals":[renderer.build_interval],"build_wall_ms":renderer.build_ms,"trace_ms":trace})
    );
    Ok(())
}

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("huge requires macOS 14+ and Metal RT");
}
