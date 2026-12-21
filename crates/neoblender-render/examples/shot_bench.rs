//! Reproducible camera tracks for the video-10x reports (explore/renderer-integrated). This driver also compiles
//! against stock 11d87b0. The MP4 path calls the same API as the CLI.
use neoblender_ir::{AnimChannel, AnimTrack, Easing, Keyframe, Scene};
use neoblender_render::{render_video_mp4_on_device, AnimSequenceRenderer, RenderDevice, VideoMode, VideoOptions};
use std::{io::Write, path::Path, time::Instant};

fn shot(name: &str, n: u32) -> Scene {
    let src = std::fs::read_to_string(format!("docs/images/readme/scenes/{name}.nb")).unwrap();
    let mut session = neoblender_dsl::SceneSession::new();
    session.eval_script(&src, true).unwrap();
    let mut s = session.scene;
    s.timeline.fps = 24.;
    s.timeline.start_frame = 0;
    s.timeline.end_frame = n - 1;
    let c = &mut s.cameras[0];
    // A pinhole on both paths. The video renderer has no exposure parameter;
    // undo the gallery's light-energy scaling in the shared input instead.
    c.dof_fstop = None;
    c.dof_focus_dist = None;
    let (gain, channel, a, b) = match name {
        "interior" => (1.74, AnimChannel::CameraPos, [-1.0, -2.58, 1.20], [0.60, -2.22, 1.00]),
        "perfume" => (
            1024.,
            AnimChannel::CameraTarget,
            [-0.061, 0., 0.065],
            [0.071, 0., 0.091],
        ),
        "machine" => (1., AnimChannel::CameraPos, [0.36, -0.93, 0.78], [0.80, -0.61, 0.82]),
        _ => panic!("unknown scene"),
    };
    for l in &mut s.lights {
        l.energy *= gain;
    }
    s.environment.strength *= gain;
    s.animations.push(AnimTrack {
        target_id: c.id.clone(),
        channel,
        keyframes: [(0, a), (n - 1, b)]
            .into_iter()
            .map(|(frame, value)| Keyframe {
                frame: frame.into(),
                value,
                easing: Easing::Linear,
            })
            .collect(),
    });
    s
}

fn main() {
    let args: Vec<_> = std::env::args().collect();
    assert_eq!(args.len(), 8, "scene w h frames spp video|independent|reference output");
    let number = |i: usize| args[i].parse::<u32>().unwrap();
    let (w, h, n, samples) = (number(2), number(3), number(4), number(5));
    assert!(n >= 2 && w > 0 && h > 0 && samples > 0);
    let s = shot(&args[1], n);
    let out = Path::new(&args[7]);
    let start = Instant::now();
    let frames: Vec<_> = (0..n)
        .map(|i| neoblender_kernel::evaluate_frame(&s, i.into()))
        .collect();
    assert!(frames
        .windows(2)
        .all(|p| p[0].camera_pos != p[1].camera_pos || p[0].camera_target != p[1].camera_target));
    let stats = match args[6].as_str() {
        "reference" => {
            // Different Sobol scrambles from both timed paths. No history.
            let mut r = AnimSequenceRenderer::new(&s, &frames[0], w, h, samples, true, false);
            assert!(r.stats.used_gpu, "GPU required for the reference sequence");
            let mut raw = std::io::BufWriter::new(std::fs::File::create(out).unwrap());
            // Optional single-frame regeneration for validation after a device error.
            let only: Option<usize> = std::env::var("REF_FRAME").ok().map(|v| v.parse().unwrap());
            let mut previous = Vec::new();
            for (i, f) in frames.iter().enumerate() {
                if only.is_some_and(|j| i != j) {
                    continue;
                }
                // Limit the opaque megakernel's command duration. Identical poses
                // use 16 consecutive sample ranges, one accumulation and one NN pass.
                let steps = if args[1] == "interior" {
                    vec![f.clone(); 16]
                } else {
                    vec![]
                };
                let img = r.render_frame(&s, f, None, &steps, i + 10007);
                assert!(img.rgba != previous, "repeated reference frame {i}");
                previous.clone_from(&img.rgba);
                raw.write_all(&img.rgba).unwrap();
                if i % 24 == 0 {
                    eprintln!("{} {i}/{n} {:.1}s", args[1], start.elapsed().as_secs_f64());
                }
            }
            raw.flush().unwrap();
            r.stats
        }
        "video" | "independent" => render_video_mp4_on_device(
            &s,
            &frames,
            None,
            w,
            h,
            VideoMode::PathTrace { samples, denoise: true },
            VideoOptions {
                temporal_stability: args[6] == "video",
                ..Default::default()
            },
            RenderDevice::Gpu,
            out,
        )
        .unwrap(),
        _ => panic!("invalid mode"),
    };
    let ms = start.elapsed().as_secs_f64() * 1000.;
    assert!(stats.used_gpu && stats.cpu_frames == 0 && stats.single_frame_gpu_frames == 0);
    let single = args[6] == "reference" && std::env::var_os("REF_FRAME").is_some();
    assert_eq!(stats.frames_rendered, if single { 1 } else { n as usize });
    println!(
        "{}",
        serde_json::json!({
            "scene": args[1], "size":[w,h], "frames": stats.frames_rendered, "spp": samples, "mode":args[6],
            "export_ms":ms, "trace_gpu_ms":stats.trace_gpu_ms, "post_gpu_ms":stats.denoise_gpu_ms,
            "as_ms":stats.build_gpu_ms + stats.refit_gpu_ms, "geometry_ms":stats.geometry_update_ms(),
            "pipe_ms":stats.write_ms, "flush_ms":stats.encoder_flush_ms, "triangles":stats.total_tris,
            "slots":stats.gpu_pipeline_slots, "static_reuse":stats.static_reuse_frames,
        })
    );
}
