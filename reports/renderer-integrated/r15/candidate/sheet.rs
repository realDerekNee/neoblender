// Untimed R15 diagnostic. Use a 24 x 24 central window, with the R12 analytical receiver.
use neoblender_render::{pathtracer, PathTraceOptions, PixelRect, RenderDevice};
use std::path::Path;

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let src = Path::new(&args[1]);
    let dest = Path::new(&args[2]);
    let gpu = args[3] != "cpu";
    neoblender_render::prepare_persistent();
    for cap in [0, 1] {
        for mirror in [0, 1] {
            for alpha in ["0.125", "0.5", "1.0"] {
                let mut session = neoblender_dsl::SceneSession::new();
                let input = src.join(format!("{mirror}-{alpha}.nb"));
                session
                    .eval_script(&std::fs::read_to_string(input).unwrap(), true)
                    .unwrap();
                session.scene.cycles = Some(neoblender_ir::CyclesSettings {
                    blur_glossy: 0.,
                    max_bounces: 2,
                    sample_clamp_direct: cap as f32,
                    sample_clamp_indirect: cap as f32,
                    ..Default::default()
                });
                let scene = &session.scene;
                let ev =
                    neoblender_kernel::evaluate_frame(scene, scene.timeline.start_frame as f64);
                let opts = PathTraceOptions {
                    width: 1920,
                    height: 1080,
                    samples: 512,
                    seed: 111,
                    denoise: false,
                    window: Some(PixelRect {
                        x: 948,
                        y: 528,
                        w: 24,
                        h: 24,
                    }),
                    device: if gpu {
                        RenderDevice::Gpu
                    } else {
                        RenderDevice::Cpu
                    },
                    ..Default::default()
                };
                pathtracer::arm_linear_capture();
                let (_, stats) = if gpu {
                    neoblender_render::render_pathtrace_gpu_only(scene, &ev, &opts).unwrap()
                } else {
                    neoblender_render::render_pathtrace_with_stats(scene, &ev, &opts)
                };
                assert_eq!(stats.device, if gpu { "metal" } else { "cpu" });
                let pixels = pathtracer::take_linear_capture().expect("missing linear output");
                assert_eq!(pixels.len(), 24 * 24);
                let bytes: Vec<_> = pixels
                    .iter()
                    .flatten()
                    .flat_map(|s| s.to_le_bytes())
                    .collect();
                std::fs::write(dest.join(format!("{cap}-{mirror}-{alpha}.f32")), bytes).unwrap();
                println!("SHEET {} {} {} {}", stats.device, cap, mirror, alpha);
            }
        }
    }
}
