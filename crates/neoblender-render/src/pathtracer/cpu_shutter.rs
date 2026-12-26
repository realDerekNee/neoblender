//! Expose a moving frame in scene-linear space. One sample budget spans
//! all poses. Filter and display the resulting film exactly once.
use super::*;

fn interval(step: u32, steps: u32, spp: u32) -> std::ops::Range<u32> {
    let boundary = |k: u32| (k as u64 * spp as u64 / steps as u64) as u32;
    boundary(step)..boundary(step + 1)
}

fn include(mean: &mut Vec<[f32; 3]>, plane: Vec<[f32; 3]>, step: u32) {
    if step == 0 {
        *mean = plane;
        return;
    }
    // Every interval covers the same time, even when the sample count
    // does not divide evenly. An extra path reduces variance, not exposure.
    let weight = 1. / (step + 1) as f32;
    debug_assert_eq!(mean.len(), plane.len());
    for (dst, src) in mean.iter_mut().zip(plane) {
        *dst = add(*dst, scale(sub(src, *dst), weight));
    }
}

pub(super) fn render(
    scene: &Scene,
    frame: &EvaluatedFrame,
    poses: &[EvaluatedFrame],
    opts: &PathTraceOptions,
) -> (ImageBuffer, PathTraceStats) {
    if poses.is_empty() || poses.iter().all(|f| crate::video::same_radiance_state(scene, frame, f)) {
        return render_pathtrace_traced(scene, frame, opts);
    }
    let spp = opts.samples.max(1);
    let steps = poses.len().min(spp as usize) as u32;
    if steps == 1 {
        return render_pathtrace_traced(scene, &poses[poses.len() / 2], opts);
    }
    let t0 = Instant::now();
    let (w, h) = (opts.width.max(1), opts.height.max(1));
    let win = Window::new(w, h, opts.window);
    let guides = (opts.denoise && w >= 4 && h >= 4 && !denoise_disabled_by_env())
        || neoblender_ir::envvar::var_os("DUMP_AOV").is_some();
    let seed = (opts.seed as u32) ^ ((opts.seed >> 32) as u32);
    let mut color = Vec::new();
    let mut albedo = Vec::new();
    let mut normal = Vec::new();
    let mut transmissive = false;
    let mut prepared: Option<(&EvaluatedFrame, Ctx<'static>)> = None;
    for i in 0..steps {
        // Public callers may supply more poses than samples. Cover the
        // entire exposure instead of silently dropping the final poses.
        let index = ((2 * i as u64 + 1) * poses.len() as u64 / (2 * steps as u64)) as usize;
        let pose = &poses[index];
        let (rays, aperture, focus) = if prepared
            .as_ref()
            .is_some_and(|(prev, _)| pose.object_world == prev.object_world && pose.bone_world == prev.bone_world)
        {
            still_camera(scene, pose, w as f64 / h as f64)
        } else {
            // Drop the old tree before building a new one on a moving shot.
            drop(prepared.take());
            let (ctx, rays, aperture, focus) = prepare_still(scene, pose, opts, true, true, |_, _| {});
            prepare_cpu_tables(&ctx);
            transmissive |= ctx.mats.iter().any(|m| m.m.transmission > 1e-4);
            prepared = Some((pose, ctx));
            (rays, aperture, focus)
        };
        let (_, ctx) = prepared.as_mut().unwrap();
        ctx.pixel_spread = 2. * rays.half_h / h as f32;
        ctx.camera_basis = Some((rays.fwd, rays.right, rays.up, rays.half_w, rays.half_h));
        let cam = CpuCam {
            w,
            h,
            win,
            eye: rays.eye,
            fwd: rays.fwd,
            right: rays.right,
            up: rays.up,
            half_w: rays.half_w,
            half_h: rays.half_h,
            aperture,
            focus,
        };
        let mode = CpuGuideMode::for_render(ctx, guides);
        let ideal = ideal_guide_samples(&ctx.mats, mode);
        let (mut c, a, n) =
            render_cpu_impl::<false>(ctx, &cam, interval(i, steps, spp), seed, None, mode, &ideal, &mut ());
        // Each pose has different haze depth and sun visibility. Applying
        // one pose's post mask to the final exposure leaves frozen silhouettes.
        if crate::haze::wanted(scene, &rays, w, h) {
            if let Some(post) = crate::haze::CameraPost::compute(scene, &ctx.env, ctx.cpu_tree().tree(), &rays, win) {
                post.apply(&mut c);
            }
        }
        include(&mut color, c, i);
        include(&mut albedo, a, i);
        include(&mut normal, n, i);
    }
    drop(prepared);
    finish_render(
        opts,
        win,
        spp,
        color,
        albedo,
        normal,
        None,
        t0.elapsed().as_secs_f64() * 1000.,
        "cpu",
        transmissive,
        scene.environment.fog_box.as_ref(),
        None,
        scene.environment.bloom.as_ref(),
        None,
        None,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use neoblender_kernel::evaluate_frame;

    fn scene() -> Scene {
        let mut session = neoblender_dsl::SceneSession::new();
        session
            .eval_script(
                r#"
env("solid", color=#000000, strength=0)
target = box(1, .2, 1) | mat("emissive_cyan", emission_strength=1)
cam("camera", pos=(0,-6,0), target=(0,0,0), lens=38)
timeline(fps=24, frames=4)
anim(target, 0..4, to_pos=(1.8,0,0), ease="linear")
"#,
                true,
            )
            .unwrap();
        session.scene
    }

    fn options(samples: u32) -> PathTraceOptions {
        PathTraceOptions {
            width: 65,
            height: 35,
            device: RenderDevice::Cpu,
            samples,
            denoise: false,
            view: ViewTransform::Standard,
            ..Default::default()
        }
    }

    #[test]
    fn disjoint_ordinals_spend_the_whole_budget() {
        for samples in 1..=65 {
            for steps in 1..=16.min(samples) {
                let mut cursor = 0;
                for i in 0..steps {
                    let range = interval(i, steps, samples);
                    assert_eq!(range.start, cursor);
                    assert!(!range.is_empty());
                    assert!(range.end - range.start <= samples.div_ceil(steps));
                    cursor = range.end;
                }
                assert_eq!(cursor, samples);
            }
        }
        assert_eq!(interval(15, 16, u32::MAX).end, u32::MAX);
    }

    #[test]
    fn exposure_averages_radiance_before_display_even_with_unequal_spp() {
        let scene = scene();
        let start = evaluate_frame(&scene, 0.);
        let end = evaluate_frame(&scene, 4.);
        let mut moved = start.clone();
        moved.camera_pos[0] += 1.8;
        moved.camera_target[0] += 1.8;
        for opts in [options(2), options(5)] {
            let center = (17 * 65 + 32) * 4 + 2;
            let half = to_image(&opts, 1, 1, &[[0.5; 3]]).rgba[2];
            assert!(half > 175);
            let sharp = render(&scene, &start, &[], &opts).0;
            assert_eq!(sharp.rgba[center], 255);
            for far in [&end, &moved] {
                let poses = [start.clone(), far.clone()];
                let (image, stats) = render(&scene, &start, &poses, &opts);
                assert_eq!(stats.device, "cpu");
                assert_eq!(image.rgba[center], half);
                assert_eq!(
                    render(&scene, &start, &[far.clone(), start.clone()], &opts).0.rgba[center],
                    half
                );
            }
            let repeated = [start.clone(), start.clone(), start.clone()];
            assert_eq!(render(&scene, &start, &repeated, &opts).0.rgba, sharp.rgba);
            let mut renderer = AnimSequenceRenderer::new_for_video(
                &scene,
                &start,
                65,
                35,
                opts.samples,
                false,
                false,
                false,
                false,
                RenderDevice::Cpu,
            )
            .with_display(ViewTransform::Standard, 0.);
            let image = renderer.render_frame(&scene, &start, None, &[start.clone(), end.clone()], 0);
            assert_eq!(image.rgba[center], half);
            assert_eq!(renderer.stats.cpu_frames, 1);
        }
    }
}
