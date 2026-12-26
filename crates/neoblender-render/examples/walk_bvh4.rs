//! Measure work rather than elapsed time.
//! cargo run -p neoblender-render --release --features bench-traversal --example walk_bvh4 -- scene.nb 1920 1200 4 out.png
use neoblender_render::{render_pathtrace_with_stats, take_bvh4_counts, PathTraceOptions, RenderDevice, ViewTransform};
use std::{env, fs, path::Path};

fn main() {
    let args: Vec<_> = env::args().collect();
    assert_eq!(args.len(), 6, "scene.nb width height samples out.png");
    let source = fs::read_to_string(&args[1]).unwrap();
    let mut session = neoblender_dsl::SceneSession::new();
    session.eval_script(&source, true).unwrap();
    let scene = session.scene;
    let frame = neoblender_kernel::evaluate_frame(&scene, 0.);
    let opts = PathTraceOptions {
        width: args[2].parse().unwrap(),
        height: args[3].parse().unwrap(),
        samples: args[4].parse().unwrap(),
        seed: 120,
        denoise: false,
        device: RenderDevice::Cpu,
        view: ViewTransform::AgXPunchy,
        exposure: 0.35,
        ..Default::default()
    };
    let _ = take_bvh4_counts();
    let (image, stats) = render_pathtrace_with_stats(&scene, &frame, &opts);
    assert_eq!(stats.device, "cpu");
    let counts = take_bvh4_counts();
    image.save_png(Path::new(&args[5])).unwrap();
    println!(
        "{}",
        serde_json::json!({
            "scene":args[1], "width":image.width,"height":image.height,"samples":opts.samples,
            "seed":opts.seed,"max_bounces":opts.max_bounces,"counts":counts
        })
    );
}
