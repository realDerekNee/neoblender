// Untimed region diagnostic. Camera and sample coordinates stay in the original film.
use neoblender_render::{PathTraceOptions, PixelRect, RenderDevice};
use std::path::Path;

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let mut session = neoblender_dsl::SceneSession::new();
    session
        .eval_script(&std::fs::read_to_string(&args[1]).unwrap(), true)
        .unwrap();
    let scene = &session.scene;
    let frame = neoblender_kernel::evaluate_frame(scene, 0.);
    let gpu = args[2] == "metal";
    let samples = args[3].parse().unwrap();
    let rect: Vec<u32> = args[4].split(',').map(|v| v.parse().unwrap()).collect();
    let opts = PathTraceOptions {
        width: args.get(6).map_or(1280, |s| s.parse().unwrap()),
        height: args.get(7).map_or(720, |s| s.parse().unwrap()),
        window: Some(PixelRect {
            x: rect[0],
            y: rect[1],
            w: rect[2],
            h: rect[3],
        }),
        samples,
        denoise: false,
        device: if gpu { RenderDevice::Gpu } else { RenderDevice::Cpu },
        seed: 42,
        ..Default::default()
    };
    let (img, stats) = if gpu {
        neoblender_render::render_pathtrace_gpu_only(scene, &frame, &opts).unwrap()
    } else {
        neoblender_render::render_pathtrace_with_stats(scene, &frame, &opts)
    };
    assert_eq!(stats.device, args[2]);
    img.save_png(Path::new(&args[5])).unwrap();
    println!(
        "{}",
        serde_json::json!({"device":stats.device,"spp":samples,"rect":rect})
    );
}
