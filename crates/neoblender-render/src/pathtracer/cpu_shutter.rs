//! Expose a moving frame in scene-linear space. One sample budget spans
//! all poses. Filter and display the resulting film exactly once.
use super::*;
use std::borrow::Cow;

pub(super) mod coverage;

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

// Movie renderers keep the same assets and environment across poses.
// CameraSequence can replace analytic lights between independent stills.
// Public callers with mutable meshes or materials never opt into this cache.
#[derive(Default)]
pub(super) struct Prepared {
    last: Option<(EvaluatedFrame, bool, Ctx<'static>)>,
    motion: Option<crate::bvh::motion::Motion>,
    lights_dirty: bool,
    #[cfg(test)]
    builds: usize,
}

fn same_geometry(a: &EvaluatedFrame, b: &EvaluatedFrame) -> bool {
    a.object_world == b.object_world && a.bone_world == b.bone_world
}

impl Prepared {
    fn sparse(scene: &Scene, frames: &[EvaluatedFrame]) -> bool {
        use crate::bvh::motion::{MAX, MIN};
        if cfg!(target_arch = "wasm32") || frames.len() < 3 || scene.objects.len() < 2 || crate::renderer_core_enabled()
        {
            return false;
        }
        let start = &frames[0];
        let Some(end) = frames[1..].iter().find(|frame| !same_geometry(start, frame)) else {
            return false;
        };
        if start.bone_world != end.bone_world {
            return false;
        }
        // This is a cost heuristic only. The builder independently checks
        // the ordered inputs of every subtree on every pose.
        let mut total = 0;
        let mut moved = 0;
        for (id, obj) in &scene.objects {
            if !obj.visible {
                continue;
            }
            if let Some(mesh) = scene.meshes.get(&obj.mesh_id) {
                total += mesh.indices.len();
                if total > MAX {
                    return false;
                }
                if start.object_world.get(id) != end.object_world.get(id) {
                    moved += mesh.indices.len();
                }
            }
        }
        total >= MIN && moved > 0 && moved <= total / 8
    }

    fn for_movie(scene: &Scene, frames: &[EvaluatedFrame]) -> Option<Self> {
        if !crate::video::stable_movie_inputs(scene) {
            return None;
        }
        let sparse = Self::sparse(scene, frames);
        if !sparse && !frames.windows(2).any(|pair| same_geometry(&pair[0], &pair[1])) {
            return None;
        }
        Some(Self {
            motion: sparse.then(Default::default),
            ..Default::default()
        })
    }

    pub(super) fn prepare(
        &mut self,
        scene: &Scene,
        next: Cow<'_, EvaluatedFrame>,
        opts: &PathTraceOptions,
        sample_maps: bool,
    ) -> (&mut Ctx<'static>, crate::haze::CameraRays, f32, f32) {
        let (w, h) = (opts.width.max(1), opts.height.max(1));
        let pose = next.as_ref();
        let reuse = self
            .last
            .as_ref()
            .is_some_and(|(prev, maps, _)| *maps == sample_maps && same_geometry(prev, pose));
        let (rays, aperture, focus) = if reuse {
            still_camera(scene, pose, w as f64 / h as f64)
        } else {
            let previous = self.last.take();
            let geometry = self.motion.as_mut().map(move |plan| {
                let prior = previous.and_then(|(fr, _, ctx)| ctx.cpu_bvh.into_inner().map(|tree| (fr, tree)));
                plan.prepare(scene, pose, prior)
            });
            let (ctx, rays, aperture, focus) =
                prepare_still_with_motion(scene, pose, opts, true, sample_maps, |_, _| {}, geometry);
            self.last = Some((next.into_owned(), sample_maps, ctx));
            #[cfg(test)]
            {
                self.builds += 1;
            }
            (rays, aperture, focus)
        };
        let (_, _, ctx) = self.last.as_mut().unwrap();
        if reuse && self.lights_dirty {
            // Use the same final triangle order and radius as prepare_still_with_motion.
            // Even a single lamp changes the selection probabilities of mesh
            // emitters and the environment. Rebuild the complete light table.
            let tree = ctx.cpu_tree().tree();
            let radius = tree
                .nodes
                .first()
                .map_or(5.0, |r| 0.5 * len(sub(r.aabb_max, r.aabb_min)).max(1.0));
            let lights = build_light_table(scene, &tree.tris, radius, &ctx.mats, &ctx.env, sample_maps);
            ctx.transport.flat_lights = u32::from(lights.flat_lights);
            ctx.lights = lights;
        }
        self.lights_dirty = false;
        ctx.pixel_spread = 2. * rays.half_h / h as f32;
        ctx.camera_basis = Some((rays.fwd, rays.right, rays.up, rays.half_w, rays.half_h));
        (ctx, rays, aperture, focus)
    }
}

/// Render a sequence of independent stills with exact per-view camera
/// data and display settings. No film, denoiser history or jitter is shared.
/// The scene is owned, keeping meshes, materials and the environment immutable for
/// the lifetime of a prepared CPU context.
pub struct CameraSequence {
    scene: Scene,
    opts: PathTraceOptions,
    prepared: Option<Box<Prepared>>,
}

impl CameraSequence {
    pub fn new(scene: Scene, opts: PathTraceOptions) -> Self {
        let reuse = (opts.trace_device() == Ok(RenderDevice::Cpu) || !gpu_backend_available())
            && neoblender_ir::envvar::var("CPU_BVH_CACHE").as_deref() != Ok("0")
            && crate::video::stable_movie_inputs(&scene);
        Self {
            scene,
            opts,
            prepared: reuse.then(Box::default),
        }
    }

    /// The stage, including the latest lights and cameras.
    pub fn scene(&self) -> &Scene {
        &self.scene
    }

    /// Release the render context and return the stage for another output.
    pub fn into_scene(self) -> Scene {
        self.scene
    }

    /// Replace all analytic lights, including their order. An empty list
    /// leaves only mesh emitters and the environment. Defer rebuilding the
    /// light table until the next pose's geometry is known.
    pub fn set_lights(&mut self, lights: Vec<neoblender_ir::Light>) {
        if let Some(prepared) = &mut self.prepared {
            prepared.lights_dirty = true;
        }
        self.scene.lights = lights;
    }

    /// Use the same camera sequence and CPU cache as [Self::render], but
    /// propagate device failure when the caller explicitly requires a GPU.
    pub fn try_render(
        &mut self,
        frame: f64,
        cameras: Vec<neoblender_ir::Camera>,
        view: ViewTransform,
        exposure: f32,
    ) -> Result<(ImageBuffer, PathTraceStats), String> {
        if self.opts.device != RenderDevice::Gpu {
            return Ok(self.render(frame, cameras, view, exposure));
        }
        self.scene.cameras = cameras;
        self.opts.view = view;
        self.opts.exposure = exposure;
        let pose = neoblender_kernel::evaluate_frame(&self.scene, frame);
        render_pathtrace_gpu_only(&self.scene, &pose, &self.opts)
    }

    /// Replace the cameras, evaluate this frame and return the same result as
    /// a fresh still. A different object or bone pose rebuilds the context.
    pub fn render(
        &mut self,
        frame: f64,
        cameras: Vec<neoblender_ir::Camera>,
        view: ViewTransform,
        exposure: f32,
    ) -> (ImageBuffer, PathTraceStats) {
        self.scene.cameras = cameras;
        self.opts.view = view;
        self.opts.exposure = exposure;
        let pose = neoblender_kernel::evaluate_frame(&self.scene, frame);
        let result = try_trace(
            &self.scene,
            &pose,
            &self.opts,
            false,
            None,
            self.prepared.as_deref_mut(),
        )
        .expect("CPU fallback always enabled");
        apply_still_look(&self.scene, &self.opts, result)
    }
}

impl AnimSequenceRenderer {
    pub(crate) fn prepare_cpu_movie(&mut self, scene: &Scene, frames: &[EvaluatedFrame]) {
        if !self.stats.used_gpu
            && (self.device == RenderDevice::Cpu || !gpu_backend_available())
            && neoblender_ir::envvar::var("CPU_BVH_CACHE").as_deref() != Ok("0")
        {
            self.cpu_movie = Prepared::for_movie(scene, frames).map(Box::new);
        }
    }
}

pub(super) fn render(
    scene: &Scene,
    frame: &EvaluatedFrame,
    poses: &[EvaluatedFrame],
    opts: &PathTraceOptions,
    cache: Option<&mut Prepared>,
) -> (ImageBuffer, PathTraceStats) {
    render_poses(scene, frame, poses.iter().map(Cow::Borrowed), opts, cache)
}

// Stream at most one new pose at a time. Preserve the ordinary still renderer
// for fully stationary exposures, including its adaptive sampling behavior.
// Until the first differing sample, the original frame represents every pose.
pub(super) fn render_poses<'f>(
    scene: &Scene,
    frame: &'f EvaluatedFrame,
    poses: impl ExactSizeIterator<Item = Cow<'f, EvaluatedFrame>>,
    opts: &PathTraceOptions,
    cache: Option<&mut Prepared>,
) -> (ImageBuffer, PathTraceStats) {
    let count = poses.len();
    let mut poses = poses.enumerate();
    let Some((prefix, first)) = poses.find(|(_, p)| !crate::video::same_radiance_state(scene, frame, p)) else {
        return try_trace(scene, frame, opts, false, None, cache).expect("CPU fallback always enabled");
    };
    let spp = opts.samples.max(1);
    let steps = count.min(spp as usize) as u32;
    let mut rest = std::iter::once((prefix, first)).chain(poses);
    let mut take = |index| {
        if index < prefix {
            Cow::Borrowed(frame)
        } else {
            rest.find(|(j, _)| *j == index)
                .expect("ascending in-range exposure indices")
                .1
        }
    };
    if steps == 1 {
        return try_trace(scene, &take(count / 2), opts, false, None, cache).expect("CPU fallback always enabled");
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
    let mut local = Prepared::default();
    let prepared = cache.unwrap_or(&mut local);
    let mut lens = defocus::Film::default();
    let mut current = defocus::Film::default();
    let mut opening = coverage::Opening::default();
    for i in 0..steps {
        // Public callers may supply more poses than samples. Cover the
        // entire exposure instead of silently dropping the final poses.
        let index = ((2 * i as u64 + 1) * count as u64 / (2 * steps as u64)) as usize;
        let pose = take(index);
        let (ctx, rays, aperture, focus) = prepared.prepare(scene, pose, opts, true);
        prepare_cpu_tables(ctx);
        transmissive |= ctx.mats.iter().any(|m| m.m.transmission > 1e-4);
        let cam = CpuCam::from_rays(win, &rays, aperture, focus);
        let mode = CpuGuideMode::for_render(ctx, guides);
        let ideal = ideal_guide_samples(&ctx.mats, mode);
        let glass = (opts.glass_samples > spp).then(|| interval(i, steps, opts.glass_samples));
        let samples = CpuSamples::new(ctx, interval(i, steps, spp), glass);
        current.reset(&cam, guides && opts.denoise && (i == 0 || !lens.radius.is_empty()));
        let (mut c, a, n) = if current.radius.is_empty() {
            render_cpu_impl::<false>(ctx, &cam, samples, seed, None, mode, &ideal, &mut ())
        } else {
            render_cpu_impl::<false>(ctx, &cam, samples, seed, None, mode, &ideal, &mut current)
        };
        if i == 0 {
            std::mem::swap(&mut lens, &mut current);
        } else {
            lens.include_pose(&current);
        }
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
        // Keep one compact snapshot only for multi-pose guided renders.
        if steps >= 4
            && i + 1 == steps / 2
            && guides
            && opts.denoise
            && Output::Still.filter(false, spp, win.film_npx(), transmissive) == Denoiser::Guided
        {
            opening = coverage::Opening::capture(&albedo, &normal);
        }
    }
    drop(local);
    let shutter = opening.mask(steps, win.w as usize, &albedo, &normal);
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
        Some(FilmState {
            lens,
            shutter,
            accumulator: None,
        }),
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
    fn cached_frames_follow_the_camera_and_rebuild_on_pose_changes() {
        let scene = scene();
        let mut cache = Prepared::default();
        let mut evaluate = |pose: &EvaluatedFrame, count: usize| {
            let opts = options(3);
            let fresh = render(&scene, pose, &[], &opts, None).0;
            let hit = render(&scene, pose, &[], &opts, Some(&mut cache)).0;
            assert_eq!(cache.builds, count);
            assert_eq!(hit.rgba, fresh.rgba);
            hit.rgba
        };
        let mut pose = evaluate_frame(&scene, 0.);
        let sharp = evaluate(&pose, 1);
        pose.camera_optics.lens_mm = Some(85.);
        let tele = evaluate(&pose, 1);
        assert_ne!(tele, sharp);
        pose.camera_optics.fstop = Some(0.5);
        pose.camera_optics.focus_distance = Some(0.75);
        let defocused = evaluate(&pose, 1);
        assert_ne!(defocused, tele);
        pose.camera_optics.focus_distance = Some(6.);
        assert_ne!(evaluate(&pose, 1), defocused);
        pose.camera_optics = Default::default();
        assert_eq!(evaluate(&pose, 1), sharp);
        pose.camera_pos[0] += 1.8;
        pose.camera_target[0] += 1.8;
        assert_ne!(evaluate(&pose, 1), sharp);
        pose = evaluate_frame(&scene, 4.);
        evaluate(&pose, 2);
        pose.bone_world.insert(
            ("rig".into(), "root".into()),
            (neoblender_ir::Mat4::IDENTITY, [0.; 3], [1.; 3]),
        );
        evaluate(&pose, 3);
        evaluate(&pose, 3);
        let mut offset = pose.clone();
        offset.camera_pos[2] += 0.5;
        let poses = [pose.clone(), offset];
        let opts = options(5);
        let fresh = render(&scene, &pose, &poses, &opts, None).0;
        let hit = render(&scene, &pose, &poses, &opts, Some(&mut cache)).0;
        assert_eq!(cache.builds, 3);
        assert_eq!(hit.rgba, fresh.rgba);
    }

    #[test]
    fn sampled_views_follow_roll_focus_display_and_geometry_without_reusing_pixels() {
        let mut stage = scene();
        let mut opts = options(2);
        opts.seed = 473;
        let mut sequence = CameraSequence::new(stage.clone(), opts.clone());
        let mut previous = None;
        for i in [0, 1, 2, 3, 0] {
            let frame = if i == 3 { 4. } else { 0. };
            let camera = &mut stage.cameras[0];
            camera.lens_mm = 45. + (i as f64 * 3.);
            camera.position[0] = i as f64 * 0.2;
            camera.up = [0.15 * i as f64, 0., 1.];
            camera.dof_fstop = (i == 2).then_some(0.7);
            camera.dof_focus_dist = (i == 2).then_some(0.4);
            opts.view = if i == 1 {
                ViewTransform::AgX
            } else {
                ViewTransform::Standard
            };
            opts.exposure = i as f32 * 0.25 - 1.;
            let fresh = render_pathtrace(&stage, &evaluate_frame(&stage, frame), &opts);
            let (got, _) = sequence.render(frame, stage.cameras.clone(), opts.view, opts.exposure);
            assert_eq!(got.rgba, fresh.rgba);
            assert_ne!(previous.as_ref(), Some(&got.rgba));
            previous = Some(got.rgba);
        }
        if let Some(prepared) = &sequence.prepared {
            assert_eq!(prepared.builds, 3);
        }
        assert_eq!(sequence.into_scene().cameras, stage.cameras);
    }

    #[test]
    fn sampled_lights_match_fresh_stills_and_keep_the_geometry() {
        let mut session = neoblender_dsl::SceneSession::new();
        session
            .eval_script(
                r#"
env("studio_softbox", strength=.2)
target = box(1.5,.5,1.2) | mat("clay")
bulb = cube(.2) | mat("emissive_cyan", emission_strength=1) | move(-1,0,.5)
light_area("key", pos=(2,-4,5), energy=400)
cam("c", pos=(0,-4,1), target=(0,0,0), lens=38)
timeline(fps=24, frames=4)
anim(target, 0..4, to_pos=(.35,0,0), ease="linear")
"#,
                true,
            )
            .unwrap();
        let mut stage = session.scene;
        let area = stage.lights[0].clone();
        let point = neoblender_ir::Light {
            id: "fill".into(),
            kind: LightKind::Point {
                position: [-1., -2., 1.],
                radius: 0.1,
            },
            color: [1., 0.1, 0.2],
            energy: 220.,
        };
        let mut moved = point.clone();
        moved.kind = LightKind::Point {
            position: [1.5, -1., 0.],
            radius: 0.2,
        };
        moved.color = [0., 0.3, 1.];
        let mut off = moved.clone();
        off.energy = 0.;
        let sun = neoblender_ir::Light {
            id: "sun".into(),
            kind: LightKind::Sun {
                direction: [0., 1., -0.2],
                angle_deg: 2.,
            },
            color: [1.; 3],
            energy: 2.,
        };
        let mut opts = options(3);
        opts.seed = 73;
        let mut sequence = CameraSequence::new(stage.clone(), opts.clone());
        assert_eq!(
            sequence.prepared.is_some(),
            neoblender_ir::envvar::var("CPU_BVH_CACHE").as_deref() != Ok("0")
        );
        let states = [
            (0., vec![]),
            (0., vec![point]),
            (0., vec![moved]),
            (0., vec![off]),
            (0., vec![area.clone(), sun.clone()]),
            (0., vec![sun.clone(), area]),
            (4., vec![]),
            (4., vec![sun]),
        ];
        let mut unlit = Vec::new();
        for (i, (time, lights)) in states.into_iter().enumerate() {
            stage.lights = lights;
            sequence.set_lights(stage.lights.clone());
            let fresh = render_pathtrace(&stage, &evaluate_frame(&stage, time), &opts);
            let (got, _) = sequence.render(time, stage.cameras.clone(), opts.view, opts.exposure);
            assert!(got.rgba == fresh.rgba, "lighting mismatch at sample {i}");
            assert_eq!(sequence.scene().lights, stage.lights);
            if i == 0 {
                unlit = got.rgba;
            } else if i == 1 {
                assert!(unlit != got.rgba);
            }
            if let Some(prepared) = &sequence.prepared {
                assert_eq!(prepared.builds, if time == 0. { 1 } else { 2 });
                let (_, _, ctx) = prepared.last.as_ref().unwrap();
                let n = stage.lights.iter().filter(|l| l.energy > 0.).count();
                assert_eq!(ctx.lights.analytic.len(), n);
                assert_eq!(ctx.lights.mesh_entry, Some(n + ctx.lights.env_entry.is_some() as usize));
                assert_eq!(ctx.transport.flat_lights, u32::from(ctx.lights.flat_lights));
            }
        }
        assert_eq!(sequence.into_scene().lights, stage.lights);
    }

    #[test]
    fn clip_reuse_excludes_file_dependencies() {
        let mut scene = scene();
        let poses = [evaluate_frame(&scene, 0.), evaluate_frame(&scene, 0.)];
        assert!(Prepared::for_movie(&scene, &poses).is_some());
        assert!(Prepared::for_movie(&scene, &poses[..1]).is_none());
        assert!(Prepared::for_movie(&scene, &[poses[0].clone(), evaluate_frame(&scene, 1.)]).is_none());
        scene.environment.camera_background_map = Some(neoblender_ir::ImageMap {
            path: "plate.png".into(),
            transform: [1., 0., 0., 0., 1., 0., 0., 0., 1.],
            wrap_s: 1001,
            wrap_t: 1001,
            flip_y: false,
            srgb: true,
            channel: 0,
            uv_set: 0,
            nearest: false,
        });
        assert!(Prepared::for_movie(&scene, &poses).is_none());
        let mut sequence = CameraSequence::new(scene.clone(), options(1));
        sequence.set_lights(Vec::new());
        assert!(sequence.prepared.is_none());
        scene.images.insert("plate.png", 1, 1, vec![255; 4]).unwrap();
        assert!(Prepared::for_movie(&scene, &poses).is_some());
        scene.environment.hdri_path = Some("environment.hdr".into());
        assert!(Prepared::for_movie(&scene, &poses).is_none());
        assert!(CameraSequence::new(scene, options(1)).prepared.is_none());
    }

    #[test]
    fn disjoint_ordinals_spend_the_whole_budget() {
        for samples in 1..=65 {
            for steps in 1..=64.min(samples) {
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
        assert_eq!(interval(63, 64, u32::MAX).end, u32::MAX);
    }

    #[test]
    fn streamed_exposure_keeps_static_prefix_and_borrowed_pose_selection() {
        let scene = scene();
        let start = evaluate_frame(&scene, 0.);
        let far = evaluate_frame(&scene, 4.);
        let center = (17 * 65 + 32) * 4 + 2;
        // Includes the first moving sample after a hold, the last sample
        // only, and a fully stationary exposure.
        for lead in [0, 1, 17, 32, 63, 64] {
            let opts = options(64);
            let poses = (0..64).map(|i| if i < lead { &start } else { &far });
            let mut cache = Prepared::default();
            let (image, stats) = render_poses(
                &scene,
                &start,
                poses.map(|p| Cow::Owned(p.clone())),
                &opts,
                Some(&mut cache),
            );
            let expected = to_image(&opts, 1, 1, &[[lead as f32 / 64.; 3]]).rgba[2];
            assert_eq!(image.rgba[center], expected, "prefix {lead}");
            assert_eq!(cache.builds, if lead == 0 || lead == 64 { 1 } else { 2 });
            assert_eq!(stats.device, "cpu");
        }
        // Two paths across six poses use indices 1 and 4, even when
        // the first change happens at an unselected index.
        let opts = options(2);
        let frames = [
            start.clone(),
            start.clone(),
            far.clone(),
            start.clone(),
            far.clone(),
            start.clone(),
        ];
        let image = render(&scene, &start, &frames, &opts, None).0;
        let reference = render(&scene, &start, &[start.clone(), far], &opts, None).0;
        assert_eq!(image.rgba, reference.rgba);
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
            let sharp = render(&scene, &start, &[], &opts, None).0;
            assert_eq!(sharp.rgba[center], 255);
            for far in [&end, &moved] {
                let poses = [start.clone(), far.clone()];
                let (image, stats) = render(&scene, &start, &poses, &opts, None);
                assert_eq!(stats.device, "cpu");
                assert_eq!(image.rgba[center], half);
                assert_eq!(
                    render(&scene, &start, &[far.clone(), start.clone()], &opts, None)
                        .0
                        .rgba[center],
                    half
                );
            }
            let repeated = [start.clone(), start.clone(), start.clone()];
            assert_eq!(render(&scene, &start, &repeated, &opts, None).0.rgba, sharp.rgba);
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
