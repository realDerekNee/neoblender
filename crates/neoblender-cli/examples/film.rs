//! File-backed OpenUniverse film benchmark. The driver builds unchanged on the sampling fix.
use neoblender_ir::{Camera, EnvPreset, EvaluatedFrame, Scene, SceneObject, Transform};
use neoblender_render::{render_video_mp4_on_device, AnimSequenceRenderer, RenderDevice, VideoMode, VideoOptions};
use std::{
    io::Write,
    path::Path,
    process::{Command, Stdio},
    time::Instant,
};

fn import(dir: &Path) -> Scene {
    let facts: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("scene.json")).unwrap()).unwrap();
    let asset = neoblender_export::import_gltf_asset(&dir.join("scene.raw.glb")).unwrap();
    eprintln!(
        "{} parts, {} materials, {} warnings {:?}",
        asset.parts.len(),
        asset.materials.len(),
        asset.warnings.len(),
        asset.warnings.iter().take(3).collect::<Vec<_>>()
    );
    let mut s = Scene::new();
    for (i, mut m) in asset.materials.into_iter().enumerate() {
        // The native Metal implementation supports solid dielectric transmission,
        // but thin-sheet transmission would force the entire shot onto CPU.
        if m.thickness == Some(0.) && m.transmission > 0. {
            m.thickness = None;
        }
        if m.alpha < 1. || m.transmission > 0. || m.maps.as_ref().is_some_and(|t| t.transparent) {
            eprintln!("special {} alpha={} transmission={}", m.name, m.alpha, m.transmission);
        }
        s.materials.insert(format!("mat{i}"), m);
    }
    for (i, p) in asset.parts.into_iter().enumerate() {
        let id = format!("{i}_{}", p.name);
        s.meshes.insert(id.clone(), p.mesh);
        s.objects.insert(
            id.clone(),
            SceneObject {
                id: id.clone(),
                mesh_id: id,
                material_id: p
                    .material
                    .map(|m| format!("mat{m}"))
                    .unwrap_or_else(|| "studio_clay".into()),
                transform: Transform::IDENTITY,
                parent: None,
                rig_attach: None,
                visible: true,
                collection: "Scene".into(),
                tags: vec![],
            },
        );
    }
    if let Some(delta) = facts.get("translation") {
        let delta: [f64; 3] = serde_json::from_value(delta.clone()).unwrap();
        let ids: Vec<_> = s
            .objects
            .keys()
            .filter(|key| key.contains("TrackedMesh"))
            .cloned()
            .collect();
        assert!(!ids.is_empty());
        for id in ids {
            s.animations.push(neoblender_ir::AnimTrack {
                target_id: id,
                channel: neoblender_ir::AnimChannel::Translation,
                keyframes: (0..240)
                    .map(|i| neoblender_ir::Keyframe {
                        frame: i as f64,
                        value: delta.map(|d| d * i as f64 / 239.),
                        easing: neoblender_ir::Easing::Linear,
                    })
                    .collect(),
            });
        }
    }
    s.lights = serde_json::from_value(facts["lights"].clone()).unwrap();
    s.environment.preset = EnvPreset::Solid;
    s.environment.bg_color = serde_json::from_value(facts["world"]["color"].clone()).unwrap();
    s.environment.strength = facts["world"]["strength"].as_f64().unwrap() as f32;
    let cam = &facts["camera"];
    let position: [f64; 3] = serde_json::from_value(cam["position"].clone()).unwrap();
    let fwd: [f64; 3] = serde_json::from_value(cam["forward"].clone()).unwrap();
    let lens_mm = cam["lens_mm"].as_f64().unwrap();
    let dist = if lens_mm > 50. { 10.7 } else { 4.7 };
    let mut target = std::array::from_fn(|i| position[i] + dist * fwd[i]);
    let mut position = position;
    let mut lens_mm = lens_mm;
    if lens_mm > 50. {
        lens_mm = 72.;
        target[2] = 1.65;
    } else {
        position[1] += 0.48;
    }
    s.cameras.push(Camera {
        position,
        target,
        lens_mm,
        ..Default::default()
    });
    s.timeline.fps = 24.;
    s.timeline.start_frame = 0;
    s.timeline.end_frame = 239;
    s
}

fn studio(duo: bool) -> Scene {
    let src = std::fs::read_to_string(if duo {
        "reports/video-10x/round3/duo.nb"
    } else {
        "reports/video-10x/production/motion.nb"
    })
    .unwrap();
    let mut session = neoblender_dsl::SceneSession::new();
    session.eval_script(&src, true).unwrap();
    let mut s = session.scene;
    let id = s
        .objects
        .keys()
        .find(|id| id.starts_with("actor"))
        .expect("actor")
        .clone();
    eprintln!("actor id {id}");
    s.timeline.fps = 24.;
    s.timeline.start_frame = 0;
    s.timeline.end_frame = 239;
    if duo {
        s.animations.push(neoblender_ir::AnimTrack {
            target_id: "teal".to_owned(),
            channel: neoblender_ir::AnimChannel::Translation,
            keyframes: (0..240)
                .map(|i| {
                    let a = std::f64::consts::TAU * (i as f64 / 239.);
                    neoblender_ir::Keyframe {
                        frame: i as f64,
                        value: [0.85 * (a + 0.48).cos(), 0.67 + 0.13 * (2. * a).sin(), 0.],
                        easing: neoblender_ir::Easing::Linear,
                    }
                })
                .collect(),
        });
    }
    s.animations.push(neoblender_ir::AnimTrack {
        target_id: id,
        channel: neoblender_ir::AnimChannel::Translation,
        keyframes: (0..240)
            .map(|i| {
                let u = i as f64 / 239.;
                let a = std::f64::consts::TAU * u;
                neoblender_ir::Keyframe {
                    frame: i as f64,
                    value: [-1.06 * a.cos(), -0.06 + 0.2 * a.sin(), 0.],
                    easing: neoblender_ir::Easing::Linear,
                }
            })
            .collect(),
    });
    s
}

fn pose(s: &Scene, i: usize) -> EvaluatedFrame {
    let mut f = neoblender_kernel::evaluate_frame(s, i as f64);
    let u = i as f64 / 239. - 0.5;
    let shift = if s.cameras[0].lens_mm > 50. {
        // Tilt down from the child to the monster while trucking right.
        f.camera_target[2] -= u;
        [2.1, 0.82, -0.35]
    } else if s.cameras[0].lens_mm == 48. {
        [0.74, 0.26, -0.12]
    } else {
        [1.35, 0.75, 0.28]
    };
    for (x, dx) in f.camera_pos.iter_mut().zip(shift) {
        *x += dx * u;
    }
    f
}

fn main() {
    let args: Vec<_> = std::env::args().collect();
    assert_eq!(args.len(), 9, "scene-dir W H spp mode start count output");
    let start = Instant::now();
    let number = |i: usize| args[i].parse::<u32>().unwrap();
    let (w, h, spp, begin, count) = (number(2), number(3), number(4), number(6) as usize, number(7) as usize);
    let out = Path::new(&args[8]);
    let dir = Path::new(&args[1]);
    let s = if dir.ends_with("motion") || dir.ends_with("duo") {
        studio(dir.ends_with("duo"))
    } else {
        import(dir)
    };
    let track: Option<[[f64; 3]; 4]> = std::fs::read(dir.join("track.json"))
        .ok()
        .map(|x| serde_json::from_slice(&x).unwrap());
    let frames: Vec<_> = (begin..begin + count)
        .map(|i| {
            if let Some([start, end, aim, to]) = track {
                let u = i as f64 / 239.;
                let interp = |a: [f64; 3], b: [f64; 3]| std::array::from_fn(|j| a[j] + (b[j] - a[j]) * u);
                let mut frame = neoblender_kernel::evaluate_frame(&s, i as f64);
                frame.camera_pos = interp(start, end);
                frame.camera_target = interp(aim, to);
                frame
            } else {
                pose(&s, i)
            }
        })
        .collect();
    #[cfg(target_os = "macos")]
    if args[5] == "coverage" {
        println!("{}", neoblender_render::video::shot_coverage(&s, &frames).unwrap());
        return;
    }
    if args[5] == "check" {
        for f in [&frames[0], &frames[frames.len() / 2], frames.last().unwrap()] {
            for (id, a) in &f.object_aabb {
                if id.starts_with("actor") || id == "teal" || f.frame == 0. {
                    eprintln!("frame {}: {id} {a:?}", f.frame);
                }
            }
        }
        return;
    }
    let output_count = std::env::var("NB_ANIM_SHOT_SPAN")
        .ok()
        .and_then(|s| s.split_once(',')?.1.parse().ok())
        .unwrap_or(count);
    let load = start.elapsed().as_secs_f64();
    eprintln!(
        "loaded in {load:.3}s, camera {:?} -> {:?}, target {:?}",
        frames[0].camera_pos,
        frames.last().unwrap().camera_pos,
        frames[0].camera_target
    );
    // Identical poses split the high sample budget into contiguous ranges.
    // No spatial or temporal jitter of the camera, just one final denoise.
    let batch = args[5] == "split";
    let evaluate = |t: f64| frames[t.floor() as usize - begin].clone();
    let stats = match args[5].as_str() {
        "video" | "split" => render_video_mp4_on_device(
            &s,
            &frames,
            if batch { Some(&evaluate) } else { None },
            w,
            h,
            VideoMode::PathTrace {
                samples: spp,
                denoise: true,
            },
            VideoOptions {
                temporal_stability: true,
                shutter: if batch { 0.5 } else { 0. },
                motion_steps: spp.div_ceil(4).clamp(1, 16),
            },
            RenderDevice::Gpu,
            out,
        )
        .unwrap(),
        #[cfg(target_os = "macos")]
        "automatic" => {
            let mut dest = std::fs::File::create_new(out).unwrap();
            let mut stats = Default::default();
            neoblender_render::video::render_auto_rgba(&s, &frames, [w, h], &mut dest, &mut stats).unwrap();
            stats
        }
        #[cfg(target_os = "macos")]
        "roll" => {
            let mut dest = std::fs::File::create_new(out).unwrap();
            let mut stats = Default::default();
            neoblender_render::video::render_transport_rgba(
                &s,
                &frames,
                [w, h],
                spp,
                &std::env::var("NB_ANIM_TRANSPORT").unwrap(),
                &mut dest,
                &mut stats,
            )
            .unwrap();
            stats
        }
        "fine" | "still" | "ref" | "raw64" => {
            let raw = args[5] == "raw64";
            let video = raw || args[5] == "fine";
            let mut pipe = raw.then(|| std::fs::File::create_new(out).unwrap());
            let mut r = AnimSequenceRenderer::new(&s, &frames[0], w, h, spp, true, video);
            assert!(r.stats.used_gpu);
            // Match video.rs for fixed 24 fps, using the public frame interface
            // when more than 16 identical-pose substeps are required.
            let mut ff = (video && !raw).then(|| {
                let mut encoder = Command::new("ffmpeg");
                encoder.args([
                    "-y",
                    "-loglevel",
                    "error",
                    "-f",
                    "rawvideo",
                    "-pixel_format",
                    "rgba",
                    "-video_size",
                    &format!("{w}x{h}"),
                    "-framerate",
                    "24",
                    "-i",
                    "pipe:0",
                    "-vf",
                    "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-crf",
                    "18",
                    "-preset",
                    "fast",
                    "-movflags",
                    "+faststart",
                ]);
                if count > 8 {
                    encoder.args([
                        "-x264-params",
                        &format!("rc-lookahead={}:sync-lookahead=0", count.div_ceil(4).clamp(8, 16)),
                    ]);
                }
                encoder.arg(out).stdin(Stdio::piped()).spawn().unwrap()
            });
            if !video {
                std::fs::create_dir_all(out).unwrap();
            }
            let mut previous = Vec::new();
            for (j, f) in frames.iter().enumerate() {
                let i = begin + j;
                let sub = vec![f.clone(); spp as usize];
                let img = r.render_frame(&s, f, None, &sub, if video { i } else { 10007 + i });
                assert_eq!(r.stats.cpu_frames + r.stats.single_frame_gpu_frames, 0);
                if previous == img.rgba {
                    eprintln!("duplicate source frame {i}");
                }
                let t = Instant::now();
                if let Some(p) = pipe.as_mut() {
                    p.write_all(&img.rgba).unwrap();
                } else if let Some(encoder) = ff.as_mut() {
                    encoder.stdin.as_mut().unwrap().write_all(&img.rgba).unwrap();
                } else {
                    img.save_png(&out.join(format!("{i:03}.png"))).unwrap();
                }
                r.stats.write_ms += t.elapsed().as_secs_f64() * 1000.;
                previous = img.rgba;
                eprintln!("frame {i} at {:.3}s", start.elapsed().as_secs_f64());
            }
            if let Some(mut encoder) = ff {
                let t = Instant::now();
                drop(encoder.stdin.take());
                assert!(encoder.wait().unwrap().success());
                r.stats.encoder_flush_ms = t.elapsed().as_secs_f64() * 1000.;
            }
            r.stats
        }
        _ => panic!("unknown mode"),
    };
    assert!(
        stats.used_gpu
            && stats.cpu_frames == 0
            && stats.single_frame_gpu_frames == 0
            && stats.frames_rendered == output_count
    );
    println!(
        "{}",
        serde_json::json!({"load_s":load,"total_s":start.elapsed().as_secs_f64(),"frames":output_count,"spp":spp,"triangles":stats.total_tris,"trace_ms":stats.trace_gpu_ms,"post_ms":stats.denoise_gpu_ms,"geometry_ms":stats.geometry_update_ms(),"pipe_ms":stats.write_ms,"flush_ms":stats.encoder_flush_ms})
    );
}
