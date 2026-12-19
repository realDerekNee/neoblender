// A translating coloured blocker throws a moving shadow. Same transform in every control.
fn motion(input: &Value, out: &str) {
    use neoblender_render::*;
    use std::io::Write;
    let (scene, frame) = setup(input);
    let (w, h) = (192, 128);
    let frames: Vec<_> = (0..17)
        .map(|i| {
            let mut f = frame.clone();
            f.frame = i as f64;
            let t = Vec3::new((i as f64 - 8.) * 0.068, 0., 0.);
            f.object_world.insert("slider".into(), Mat4::from_translation(t));
            let a = f.object_aabb.get_mut("slider").unwrap();
            a.min = a.min + t;
            a.max = a.max + t;
            f.scene_aabb = f.object_aabb.values().fold(Aabb::EMPTY, |a, b| a.merge(b));
            f
        })
        .collect();
    for (tag, spp, denoise) in [("reference", 256, false), ("still", 64, true)] {
        let mut file = std::fs::File::create(format!("{out}/{tag}.rgba")).unwrap();
        for f in &frames {
            let (image, stats) = render_pathtrace_with_stats(
                &scene,
                f,
                &PathTraceOptions {
                    width: w,
                    height: h,
                    samples: spp,
                    seed: if denoise { 42 } else { 79103 },
                    denoise,
                    device: RenderDevice::Gpu,
                    ..Default::default()
                },
            );
            assert_eq!(stats.device, "metal");
            file.write_all(&image.rgba).unwrap();
        }
    }
    // RENDER_VIDEO
    println!("{stats:?}");
    assert_eq!(stats.cpu_frames, 0);
}
