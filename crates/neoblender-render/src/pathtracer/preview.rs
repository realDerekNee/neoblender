//! Progressive rendering of prepared geometry with an editable camera.
use super::*;

/// Display filter for a progressive film. Changing it preserves all samples.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreviewFilter {
    Off,
    Atrous,
    Guided,
}

/// Camera of a frozen preview frame. Position and target are in scene units,
/// with Z up by default. Lens and sensor width are always in millimeters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PreviewCamera {
    pub position: [f64; 3],
    pub target: [f64; 3],
    pub up: [f64; 3],
    pub lens_mm: f64,
    pub sensor_width_mm: f64,
}

/// A CPU still with adjustable framing and focus.
/// Unlike [`Progressive`], this owns its film and can return a display
/// image, including the scene's atmosphere, bloom and lens settings.
/// It takes uniform samples and optionally uses the built-in A-Trous filter.
/// It does not perform adaptive stopping or the liquid pilot passes.
pub struct CpuPreview {
    ctx: Ctx<'static>,
    cam: CpuCam,
    frame: f64,
    timeline: Option<neoblender_kernel::StaticSceneCamera>,
    original: PreviewCamera,
    camera: PreviewCamera,
    // An authored f-stop without an explicit distance tracks the target.
    fstop: Option<f64>,
    focus_distance: Option<f64>,
    units: neoblender_ir::Units,
    opts: PathTraceOptions,
    atmosphere: crate::haze::CameraAtmosphere,
    post: Option<crate::haze::CameraPost>,
    bloom: Option<neoblender_ir::BloomSettings>,
    look: Option<neoblender_ir::LookSettings>,
    mode: CpuGuideMode,
    filter: PreviewFilter,
    ideal: Vec<[f32; 4]>,
    world: Option<cpu_film::WorldTiles>,
    color: Vec<[f32; 3]>,
    guides: CpuGuidePlanes,
    lens: defocus::Film,
    // An ideal pixel reuses the two guide slots for its deterministic sums.
    // All other slots continue accumulating the sampled guides as usual.
    fixed: Vec<bool>,
    // Row-major prefix that already contains sample opts.samples.
    partial: usize,
    resolved: [Option<Vec<[f32; 3]>>; 3],
}

impl CpuPreview {
    fn pixel_count(width: u32, height: u32) -> Result<usize, String> {
        let count = u64::from(width) * u64::from(height);
        if count == 0 || count > (isize::MAX as u64 / 36).min(u32::MAX as u64 / 4) {
            return Err("invalid preview dimensions".into());
        }
        Ok(count as usize)
    }

    /// Snapshot the geometry, lighting and camera of `frame`. Scene edits
    /// after this call cannot change the film. No pixels are traced yet.
    pub fn new(
        scene: &Scene,
        frame: &EvaluatedFrame,
        width: u32,
        height: u32,
        max_bounces: u32,
        seed: u32,
        denoise: bool,
    ) -> Result<Self, String> {
        let count = Self::pixel_count(width, height)?;
        let denoise = denoise && width >= 4 && height >= 4;
        let opts = PathTraceOptions {
            width,
            height,
            max_bounces,
            samples: 0,
            seed: seed as u64,
            denoise,
            device: RenderDevice::Cpu,
            ..Default::default()
        };
        let (ctx, rays, aperture, focus) = prepare_still(scene, frame, &opts, true, true, |_, _| {});
        prepare_cpu_tables(&ctx);
        let win = Window::full(width, height);
        let atmosphere = crate::haze::CameraAtmosphere::of(scene);
        let post = atmosphere.project(&ctx.env, ctx.cpu_tree().tree(), &rays, win);
        let cam = CpuCam::from_rays(win, &rays, aperture, focus);
        let (eye, target, up, optics) = resolve_camera(scene, frame, width as f64 / height as f64, None);
        let camera = PreviewCamera {
            position: eye.to_array(),
            target: target.to_array(),
            up: up.to_array(),
            lens_mm: optics.lens_mm,
            sensor_width_mm: optics.sensor_width_mm,
        };
        let mode = CpuGuideMode::for_render(&ctx, denoise);
        let ideal = ideal_guide_samples(&ctx.mats, mode);
        // A fresh render can reload external assets. Only promise the same
        // result when every surface and the world belong to this snapshot.
        let timeline = if scene.external_blends.is_empty() && crate::video::stable_movie_inputs(scene) {
            neoblender_kernel::StaticSceneCamera::new(scene, frame)
        } else {
            None
        };
        Ok(Self {
            world: cpu_film::WorldTiles::new(&ctx, &cam, mode),
            lens: defocus::Film::new(&cam, denoise),
            ctx,
            cam,
            frame: frame.frame,
            timeline,
            original: camera,
            camera,
            fstop: optics.dof_fstop,
            focus_distance: optics.dof_focus_dist,
            units: scene.units,
            opts,
            atmosphere,
            post,
            bloom: scene.environment.bloom.clone(),
            look: scene.environment.look,
            mode,
            filter: if denoise {
                PreviewFilter::Atrous
            } else {
                PreviewFilter::Off
            },
            ideal,
            color: vec![[0.; 3]; count],
            guides: CpuGuidePlanes::new(count, mode),
            fixed: Vec::new(),
            partial: 0,
            resolved: [None, None, None],
        })
    }

    /// Number of complete samples per pixel. A pending pass counts only
    /// once all pixels have received it.
    pub fn samples(&self) -> u32 {
        self.opts.samples
    }

    /// Selected time, unchanged by manual framing and focus edits.
    pub fn frame(&self) -> f64 {
        self.frame
    }

    /// Whether the snapshot can sample its camera at other times without
    /// re-evaluating geometry or reloading external assets.
    pub fn can_set_frame(&self) -> bool {
        self.timeline.is_some()
    }

    /// Seek the original camera animation, including roll and depth of
    /// field. Even seeking to the current time replaces manual edits.
    /// Returns true only when the film restarts. Errors preserve all state.
    pub fn set_frame(&mut self, frame: f64) -> Result<bool, String> {
        let timeline = self.timeline.as_ref().ok_or(
            "setFrame requires a self-contained scene with only camera animation. Create a new preview for this frame.",
        )?;
        let authored = timeline.sample(frame)?;
        // Match resolve_camera's up fallback. A coincident eye and target
        // would require its scene-dependent fallback, so reframe rejects it.
        let up = Vec3::from_array(authored.up);
        let camera = PreviewCamera {
            position: authored.position,
            target: authored.target,
            up: if up.length_sq() > 1e-8 {
                up.normalized()
            } else {
                Vec3::Z
            }
            .to_array(),
            lens_mm: authored.lens_mm,
            sensor_width_mm: authored.sensor_width_mm,
        };
        let changed = self.reframe(camera, self.cam.win, Some(&authored))?;
        // A hold still selects a new time and reset point for set_camera.
        self.frame = frame;
        self.original = camera;
        self.fstop = authored.dof_fstop;
        self.focus_distance = authored.dof_focus_dist;
        Ok(changed)
    }

    /// Current framing, initially resolved at the preview's animation frame.
    pub fn camera(&self) -> PreviewCamera {
        self.camera
    }

    /// Current focus plane (scene units) and f-number. Without an explicit
    /// distance the plane tracks the current target. A pinhole returns None.
    pub fn focus(&self) -> Option<(f64, f64)> {
        let fstop = self.fstop.filter(|&f| f > 0.)?;
        let distance = self.focus_distance.unwrap_or_else(|| {
            (Vec3::from_array(self.camera.target) - Vec3::from_array(self.camera.position)).length()
        });
        // Match lens_settings while retaining the f64 camera values for edits.
        Some((distance.max(1e-6 / self.units.to_meters_scale()), fstop.max(0.1)))
    }

    /// Change the film resolution while keeping the evaluated scene, camera
    /// and focus. Auto-framing is not run again. Films with guides need at
    /// least 4x4. Only a successful size change discards sample progress.
    pub fn resize(&mut self, width: u32, height: u32) -> Result<bool, String> {
        if (width, height) == (self.cam.w, self.cam.h) {
            return Ok(false);
        }
        let count = Self::pixel_count(width, height)?;
        if self.opts.denoise && (width < 4 || height < 4) {
            return Err("a preview with denoising guides needs dimensions of at least 4x4".into());
        }
        // Use the web preview's working-set limit even for native resizes.
        let bytes_per_pixel = if self.opts.denoise { 98 } else { 24 };
        if count > u32::MAX as usize / bytes_per_pixel {
            return Err("requested preview resolution exceeds the resize limit".into());
        }
        // Reserve before changing any lengths, camera state or sample sums.
        // Retain capacity when switching down for a drag and back up at rest.
        let extra = count.saturating_sub(self.color.len());
        let grow = |plane: &mut Vec<[f32; 3]>| {
            plane
                .try_reserve_exact(extra)
                .map_err(|_| "not enough memory to resize the preview")
        };
        grow(&mut self.color)?;
        if self.opts.denoise {
            grow(&mut self.guides.albedo)?;
            grow(&mut self.guides.normal)?;
            if !self.lens.radius.is_empty() {
                self.lens
                    .radius
                    .try_reserve_exact(extra)
                    .map_err(|_| "not enough memory to resize the preview")?;
            }
        }
        self.reframe(self.camera, Window::full(width, height), None)
    }

    /// Reframe the same evaluated geometry, materials, lights and time.
    /// `None` restores the selected frame's camera. Explicit [Self::set_focus] edits
    /// remain in effect. Returns true if the film had to restart.
    pub fn set_camera(&mut self, camera: Option<PreviewCamera>) -> Result<bool, String> {
        let camera = camera.unwrap_or(self.original);
        if camera == self.camera {
            return Ok(false);
        }
        self.reframe(camera, self.cam.win, None)
    }

    fn reframe(
        &mut self,
        camera: PreviewCamera,
        win: Window,
        authored: Option<&neoblender_ir::Camera>,
    ) -> Result<bool, String> {
        let eye = Vec3::from_array(camera.position);
        let target = Vec3::from_array(camera.target);
        let up = Vec3::from_array(camera.up);
        if [eye, target, up]
            .iter()
            .any(|v| !v.to_f32_array().iter().all(|n| n.is_finite()))
        {
            return Err("camera vectors must contain finite coordinates in the renderer's range".into());
        }
        let distance = (target - eye).length();
        if distance <= 1e-5 || !(distance as f32).is_finite() {
            return Err("camera position and target must be distinct and within range".into());
        }
        if up.length_sq() <= 1e-8 {
            return Err("camera up vector is too small".into());
        }
        if [camera.lens_mm, camera.sensor_width_mm]
            .iter()
            .any(|&n| n <= 0. || !(n as f32).is_normal())
        {
            return Err("camera lens and sensor width must be positive finite millimeters".into());
        }
        let edited;
        let optics = if let Some(source) = authored {
            source
        } else {
            edited = neoblender_ir::Camera {
                lens_mm: camera.lens_mm,
                sensor_width_mm: camera.sensor_width_mm,
                dof_fstop: self.fstop,
                dof_focus_dist: self.focus_distance,
                ..Default::default()
            };
            &edited
        };
        // Both resolve_camera and set_frame already normalized authored up.
        let up = if authored.is_some() || camera.up == self.original.up {
            up
        } else {
            up.normalized()
        };
        let aspect = win.film_w as f64 / win.film_h as f64;
        let (rays, aperture, focus) = project_camera(eye, target, up, optics, self.units, aspect);
        if !aperture.is_finite() || !focus.is_finite() {
            return Err("camera depth of field exceeds the renderer's range".into());
        }
        let cam = CpuCam::from_rays(win, &rays, aperture, focus);
        // Keep even a change invisible to f32 rays (e.g. a more distant
        // target on the same line) so the next orbit uses the new pivot.
        self.camera = camera;
        if self.cam == cam {
            return Ok(false);
        }
        // A pure focus pull has the same pinhole projection. Preserve
        // the atmosphere and its visibility queries, as set_focus does.
        if cam
            == (CpuCam {
                aperture,
                focus,
                ..self.cam
            })
        {
            self.cam = cam;
            self.reset_film();
            return Ok(true);
        }
        self.opts.width = cam.w;
        self.opts.height = cam.h;
        self.ctx.pixel_spread = 2. * rays.half_h / cam.h as f32;
        self.ctx.camera_basis = Some((rays.fwd, rays.right, rays.up, rays.half_w, rays.half_h));
        self.post = self
            .atmosphere
            .project(&self.ctx.env, self.ctx.cpu_tree().tree(), &rays, cam.win);
        self.cam = cam;
        self.reset_film();
        Ok(true)
    }

    /// Distance along the optical axis to the first camera-visible surface
    /// at the center of a top-left-origin pixel, in scene units. A pinhole
    /// ray ignores lens blur and consumes no samples. Sky returns `None`.
    pub fn focus_distance(&self, x: u32, y: u32) -> Result<Option<f32>, String> {
        if x >= self.cam.w || y >= self.cam.h {
            return Err("focus pixel outside preview bounds".into());
        }
        Ok(self.pick_focus(x as f32 + 0.5, y as f32 + 0.5))
    }

    /// Pick in the continuous image, from (0, 0) at the top left to
    /// (1, 1) at the bottom right. The displayed image and the active
    /// film may have different resolutions with the same framing.
    pub fn focus_distance_at(&self, u: f64, v: f64) -> Result<Option<f32>, String> {
        if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
            return Err("focus coordinates must be finite and in [0, 1]".into());
        }
        Ok(self.pick_focus((u * self.cam.w as f64) as f32, (v * self.cam.h as f64) as f32))
    }

    fn pick_focus(&self, x: f32, y: f32) -> Option<f32> {
        let dir = self.cam.dir(x, y);
        let (hit, _) = cpu_samples::primary_ray(&self.ctx, &self.cam, dir);
        hit.map(|hit| hit.t * dot(dir, self.cam.fwd))
    }

    /// Set (positive distance in scene units, f-stop >= 0.1) or use
    /// `None` for a pinhole. Return true only when the effective optics
    /// change, discarding all passes, including any partial pass.
    pub fn set_focus(&mut self, dof: Option<(f64, f64)>) -> Result<bool, String> {
        if let Some((distance, fstop)) = dof {
            if distance <= 0. || !(distance as f32).is_normal() {
                return Err("focus distance must be finite, positive and representable as f32".into());
            }
            if fstop < 0.1 || !(fstop as f32).is_finite() {
                return Err("fstop must be finite, at least 0.1 and representable as f32".into());
            }
        }
        let (aperture, focus) = lens_settings(self.camera.lens_mm, self.units, dof);
        if !aperture.is_finite() {
            return Err("lens aperture exceeds the renderer's range".into());
        }
        self.focus_distance = dof.map(|(distance, _)| distance);
        self.fstop = dof.map(|(_, fstop)| fstop);
        if (self.cam.aperture, self.cam.focus) == (aperture, focus) {
            return Ok(false);
        }

        // Geometry and the pinhole post effects are unchanged. Both tile
        // coverage and the accumulated solid-world prefix depend on the lens.
        self.cam.aperture = aperture;
        self.cam.focus = focus;
        self.reset_film();
        Ok(true)
    }

    fn reset_film(&mut self) {
        self.resolved = [None, None, None];
        self.world = cpu_film::WorldTiles::new(&self.ctx, &self.cam, self.mode);
        let count = self.cam.w as usize * self.cam.h as usize;
        let zero = |plane: &mut Vec<[f32; 3]>| {
            plane.clear();
            plane.resize(count, [0.; 3]);
        };
        self.lens.reset(&self.cam, self.opts.denoise);
        zero(&mut self.color);
        if self.opts.denoise {
            zero(&mut self.guides.albedo);
            zero(&mut self.guides.normal);
        }
        self.fixed.clear();
        self.partial = 0;
        self.opts.samples = 0;
    }

    /// Change the display filter without tracing or modifying the film.
    /// Create a preview with denoising enabled to collect the guides needed
    /// to switch between all three modes.
    pub fn set_filter(&mut self, filter: PreviewFilter) -> Result<(), String> {
        if filter != PreviewFilter::Off && !self.opts.denoise {
            return Err("filter needs a preview created with denoising enabled and dimensions at least 4x4".into());
        }
        if self.filter != filter {
            // Retain at most 32 MiB of additional HDR pixels across switches.
            // Larger films keep just the current result, as before.
            if self.color.len() > (32 << 20) / (2 * size_of::<[f32; 3]>()) {
                self.resolved[self.filter as usize] = None;
            }
            self.filter = filter;
        }
        Ok(())
    }

    /// Pixels already traced in the next sample pass. Zero at a checkpoint.
    pub fn partial_pixels(&self) -> u32 {
        self.partial as u32
    }

    /// Trace at most `max_pixels` of the next sample, in row-major order.
    /// The return value counts pixels remaining to reach the checkpoint.
    /// Pause between calls or call [Self::advance] to finish a pending pass.
    /// A partial pass cannot be displayed or mistaken for a complete film.
    pub fn step(&mut self, max_pixels: u32) -> Result<u32, String> {
        if max_pixels == 0 {
            return Err("step requires at least one pixel".into());
        }
        let start = self.samples();
        let end = start.checked_add(1).ok_or("preview sample count overflow")?;
        let next = self.partial.saturating_add(max_pixels as usize).min(self.color.len());
        self.trace_range(self.partial..next, start, end);
        let remaining = self.color.len() - next;
        self.partial = if remaining == 0 {
            self.opts.samples = end;
            0
        } else {
            next
        };
        Ok(remaining as u32)
    }

    /// Add `samples` complete passes to the last checkpoint and return the
    /// total. A pass started with [Self::step] counts as the first one.
    pub fn advance(&mut self, samples: u32) -> Result<u32, String> {
        if samples == 0 {
            return Err("advance requires at least one sample".into());
        }
        let start = self.samples();
        let end = start.checked_add(samples).ok_or("preview sample count overflow")?;
        if self.partial > 0 {
            self.step(u32::MAX)?;
        }
        if self.samples() < end {
            self.trace_range(0..self.color.len(), self.samples(), end);
            self.opts.samples = end;
        }
        Ok(end)
    }

    fn trace_range(&mut self, pixels: std::ops::Range<usize>, start: u32, end: u32) {
        self.resolved = [None, None, None];
        let fixed = &self.fixed;
        let (cam, ctx, mode, seed) = (&self.cam, &self.ctx, self.mode, self.opts.seed as u32);
        let trace = CpuTrace::new(ctx);
        let span = cam.work_span();
        let chunks = pixels.len().div_ceil(span);
        let begin = pixels.start;
        // Each partial pass can span many step() calls. Advance the
        // shared solid-world sum once, when the first pixel starts it.
        if begin == 0 {
            if let Some(world) = &mut self.world {
                world.advance::<false>(start..end);
            }
        }
        let world = self.world.as_ref();
        self.color[pixels.clone()]
            .par_chunks_mut(span)
            .zip(self.guides.chunks_in(pixels.clone(), span, chunks))
            .zip(self.lens.bands_in(pixels, span, chunks))
            .enumerate()
            .for_each(|(chunk, ((pixels, mut guides), mut lens))| {
                use cpu_lightmix::Record;
                for (px, color) in pixels.iter_mut().enumerate() {
                    let idx = begin + chunk * span + px;
                    if let Some(bg) = world.and_then(|w| w.at(idx)) {
                        let prefix = cpu_film::WorldSums {
                            color: *color,
                            albedo: guides.as_ref().map_or([0.; 3], |(a, _)| a[px]),
                            ..Default::default()
                        };
                        let sums = bg.accumulate::<false>(ctx, cam, idx, seed, start..end, prefix);
                        *color = sums.color;
                        if let Some((albedo, _)) = guides.as_mut() {
                            albedo[px] = sums.albedo;
                        }
                        continue;
                    }
                    let (x, y) = cam.frame_xy(idx);
                    let mode = if fixed.get(idx) == Some(&true) {
                        CpuGuideMode::Off
                    } else {
                        mode
                    };
                    lens.pixel(px);
                    let mut sum = *color;
                    let (mut a, mut n) = guides.as_ref().map_or(([0.; 3], [0.; 3]), |(a, n)| (a[px], n[px]));
                    for si in start..end {
                        let (mut sampler, o, d) = cam.ray(x, y, seed, si);
                        let mut split = GlassSplitSample::default();
                        let p = trace_recorded::<false>(&trace, o, d, &mut sampler, &mut split, mode, &mut lens);
                        sum = add(sum, p.l);
                        if mode != CpuGuideMode::Off {
                            a = add(a, p.albedo);
                            n = add(n, p.normal);
                        }
                    }
                    *color = sum;
                    if let Some((albedo, normal)) = guides.as_mut() {
                        albedo[px] = a;
                        normal[px] = n;
                    }
                }
            });
    }

    fn prepare_fixed_guides(&mut self) {
        if self.ideal.is_empty() || !self.fixed.is_empty() {
            return;
        }
        // Center-ray classification, lens rays and the scene are independent
        // of the accumulating film. Store unscaled sums so even an odd
        // checkpoint preserves the original multiply then divide order.
        let (cam, ctx, ideal) = (&self.cam, &self.ctx, &self.ideal);
        let world = self.world.as_ref();
        self.fixed = self
            .guides
            .albedo
            .par_iter_mut()
            .zip(&mut self.guides.normal)
            .enumerate()
            .map(|(idx, (a, n))| {
                if world.and_then(|w| w.at(idx)).is_some() {
                    return false;
                }
                let (x, y) = cam.frame_xy(idx);
                if let Some((ga, gn)) = cpu_ideal_guide(ctx, cam, x, y, ideal, ideal.len() as f32, None) {
                    *a = ga;
                    *n = gn;
                    true
                } else {
                    false
                }
            })
            .collect();
    }

    fn resolve(&mut self) -> Vec<[f32; 3]> {
        let samples = self.samples() as f32;
        let inv = 1. / samples;
        let average = |sums: &[[f32; 3]]| sums.iter().map(|&rgb| scale(rgb, inv)).collect::<Vec<_>>();
        let mut hdr = average(&self.color);
        if self.filter != PreviewFilter::Off {
            self.prepare_fixed_guides();
            let scale_fixed = samples / self.ideal.len().max(1) as f32;
            let guide = |sums: &[[f32; 3]]| {
                if self.fixed.is_empty() {
                    return average(sums);
                }
                sums.iter()
                    .enumerate()
                    .map(|(idx, &rgb)| {
                        let sum = if self.fixed.get(idx) == Some(&true) {
                            scale(rgb, scale_fixed)
                        } else {
                            rgb
                        };
                        scale(sum, inv)
                    })
                    .collect()
            };
            let mut albedo = guide(&self.guides.albedo);
            let mut normal = guide(&self.guides.normal);
            defocus::prepare(
                self.cam.w as usize,
                self.samples(),
                self.filter == PreviewFilter::Guided,
                &self.lens.radius,
                &mut hdr,
                &mut albedo,
                &mut normal,
            );
            let buffers = DenoiseBuffers {
                width: self.cam.w,
                height: self.cam.h,
                color: hdr,
                albedo,
                normal,
                depth: Vec::new(),
            };
            hdr = if self.filter == PreviewFilter::Guided {
                buffers.planes().guided_with_radius(self.samples(), &self.lens.radius)
            } else {
                denoise_atrous(&buffers, 4)
            };
        }
        if let Some(post) = &self.post {
            post.apply(&mut hdr);
        }
        if let Some(bloom) = &self.bloom {
            crate::bloom::apply(&mut hdr, self.cam.w as usize, self.cam.h as usize, bloom);
        }
        hdr
    }

    /// Display the current film. Exposure and view changes reuse the
    /// previous linear resolve, including any denoising and bloom.
    pub fn image(&mut self, view: ViewTransform, exposure: f32) -> Result<ImageBuffer, String> {
        if self.partial != 0 {
            return Err("partial preview pass: finish it with step() or advance() before displaying".into());
        }
        if self.samples() == 0 {
            return Err("call advance() before displaying the preview".into());
        }
        if !exposure.is_finite() {
            return Err("exposure must be finite".into());
        }
        let index = self.filter as usize;
        if self.resolved[index].is_none() {
            self.resolved[index] = Some(self.resolve());
        }
        self.opts.view = view;
        self.opts.exposure = exposure;
        let mut img = to_image(
            &self.opts,
            self.cam.w,
            self.cam.h,
            self.resolved[index].as_ref().unwrap(),
        );
        if let Some(look) = &self.look {
            crate::look::apply_look(&mut img, look, self.opts.seed);
        }
        Ok(img)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn preview_at(scene: &Scene, frame: f64, w: u32, h: u32) -> CpuPreview {
        let pose = neoblender_kernel::evaluate_frame(scene, frame);
        CpuPreview::new(scene, &pose, w, h, 5, 21, true).unwrap()
    }

    #[test]
    fn seeking_reuses_geometry_and_matches_fresh_fractional_camera_samples() {
        use neoblender_ir::{AnimChannel, Keyframe};
        let mut s = neoblender_dsl::SceneSession::new();
        s.eval_script(
            r#"units("mm")
orb=sphere(310,16,10) | mat("clear_glass",roughness=.01)
lamp=box(300,200,600) | move(480,400,0) | mat("emissive_cyan")
cam("main",pos=(0,-4000,0))
cam("hero",pos=(0,-3000,0),target=(0,0,0),lens=42)
dolly_cam("hero",0..8,from=(0,-3000,0),to=(1600,-2400,700),target=(0,0,0),ease="smooth")
anim_cam("hero",0..8,lens=(32,64),focus=(2500,3400),fstop=(.5,1.5),ease="linear")
anim_cam("main",0..8,lens=(20,24),ease="linear")"#,
            true,
        )
        .unwrap();
        let scene = &mut s.scene;
        // Legacy target keys use "main" as an alias, unlike optical keys.
        let aim = scene
            .animations
            .iter_mut()
            .find(|t| t.channel == AnimChannel::CameraTarget)
            .unwrap();
        aim.target_id = "main".into();
        aim.keyframes.last_mut().unwrap().value = [100., 0., 60.];
        let key = |frame, value| Keyframe {
            frame,
            value,
            easing: Default::default(),
        };
        scene.cameras[0].up_keys = vec![key(0., [0., 0., 1.]), key(8., [1., 0., 2.])];
        let mut p = preview_at(scene, 0., 37, 23);
        assert!(p.can_set_frame());
        let tris = p.ctx.cpu_tris().as_ptr();
        p.set_filter(PreviewFilter::Guided).unwrap();
        p.advance(1).unwrap();
        p.step(17).unwrap();
        assert!(!p.set_frame(-1.25).unwrap());
        assert_eq!((p.frame(), p.samples(), p.partial_pixels()), (-1.25, 1, 17));
        for f in [3.125, 8., 0., 6.5] {
            assert!(p.set_frame(f).unwrap());
            assert_eq!((p.frame(), p.samples(), p.partial_pixels()), (f, 0, 0));
            assert_eq!(p.ctx.cpu_tris().as_ptr(), tris);
            assert!(p.fixed.is_empty() && p.resolved.iter().all(Option::is_none));
            assert_eq!(p.filter, PreviewFilter::Guided);
            assert_eq!(p.camera().lens_mm, 32. + 4. * f);
            let mut fresh = preview_at(scene, f, 37, 23);
            fresh.set_filter(PreviewFilter::Guided).unwrap();
            assert_eq!(p.camera(), fresh.camera());
            assert!(p.cam == fresh.cam);
            p.step(41).unwrap();
            assert!(!p.set_frame(f).unwrap());
            assert_eq!(p.partial_pixels(), 41);
            p.advance(2).unwrap();
            fresh.advance(2).unwrap();
            assert!(p.color == fresh.color && p.guides.normal == fresh.guides.normal);
            let image = |p: &mut CpuPreview| p.image(ViewTransform::AgX, 0.).unwrap().rgba;
            assert!(image(&mut p) == image(&mut fresh));
            p.step(29).unwrap();
        }
    }

    #[test]
    fn seeking_restores_auto_framing_and_target_focus_after_manual_edits() {
        let mut s = neoblender_dsl::SceneSession::new();
        s.eval_script(
            r#"part=box(1,1,1) | move(1,0,0)
floor=plane(20,20)
cam("hero",frame="all",lens=32,dof_fstop=1.2)
anim_cam("hero",0..8,lens=(32,64),ease="linear")"#,
            true,
        )
        .unwrap();
        let mut p = preview_at(&s.scene, 0., 27, 13);
        let start = p.camera();
        p.set_focus(Some((1., 2.))).unwrap();
        p.set_camera(Some(PreviewCamera {
            position: [0., -3., 1.],
            ..start
        }))
        .unwrap();
        p.resize(13, 27).unwrap();
        assert!(p.set_frame(5.5).unwrap());
        let mut fresh = preview_at(&s.scene, 5.5, 13, 27);
        assert!(p.cam == fresh.cam);
        let selected = p.camera();
        assert_eq!(selected.position, start.position);
        assert_eq!(selected.target, [1., 0., 0.]);
        assert_eq!(selected.lens_mm, 54.);
        let side = PreviewCamera {
            position: [1., -2., 0.],
            ..selected
        };
        p.set_camera(Some(side)).unwrap();
        assert_eq!(p.cam.focus, 2.);
        p.set_camera(None).unwrap();
        assert_eq!(p.camera(), selected);
        p.set_focus(None).unwrap();
        assert!(p.set_frame(p.frame()).unwrap());
        assert!(p.cam == fresh.cam);
        p.advance(2).unwrap();
        fresh.advance(2).unwrap();
        assert!(p.color == fresh.color);
    }

    #[test]
    fn unsafe_or_degenerate_seeks_preserve_film_and_selected_time() {
        use neoblender_ir::AnimChannel;
        let mut s = neoblender_dsl::SceneSession::new();
        s.eval_script(
            r#"part=box(1,1,1)
cam("hero",pos=(0,-4,0),target=(0,0,0))
dolly_cam("hero",0..8,from=(0,-4,0),to=(0,4,0),target=(0,0,0),ease="linear")"#,
            true,
        )
        .unwrap();
        let check = |scene: &Scene, supported: bool| {
            let mut p = preview_at(scene, 1.25, 17, 9);
            let mut fresh = preview_at(scene, 1.25, 17, 9);
            assert_eq!(p.can_set_frame(), supported);
            let original = p.camera();
            p.advance(1).unwrap();
            p.step(23).unwrap();
            for f in [f64::NAN, f64::INFINITY, 4.] {
                assert!(p.set_frame(f).is_err());
            }
            if !supported {
                assert!(p.set_frame(2.).unwrap_err().contains("camera animation"));
            }
            assert_eq!((p.frame(), p.samples(), p.partial_pixels()), (1.25, 1, 23));
            assert_eq!(p.camera(), original);
            p.advance(1).unwrap();
            fresh.advance(2).unwrap();
            assert!(p.color == fresh.color);
        };
        check(&s.scene, true);
        s.scene.external_blends.push("external.blend".into());
        check(&s.scene, false);
        s.scene.external_blends.clear();
        s.eval_script("turntable(part,0..8,deg=180)", false).unwrap();
        check(&s.scene, false);
        for channel in [
            AnimChannel::BoneRotDeg { bone: "arm".into() },
            AnimChannel::IkTarget {
                tip_bone: "tip".into(),
                chain: 1,
            },
        ] {
            s.scene.animations.last_mut().unwrap().channel = channel;
            check(&s.scene, false);
        }
    }

    #[test]
    fn resize_reprojects_the_edited_frame_and_matches_fresh_filters() {
        let mut s = neoblender_dsl::SceneSession::new();
        s.eval_script(
            r#"orb=sphere(.5,16,10) | mat("clear_glass",roughness=.01)
lamp=box(.3,.2,.6) | move(.68,.4,0) | mat("emissive_cyan")
cam("view",pos=(0,-4,1),target=(0,0,0),lens=42)
look("cinema")"#,
            true,
        )
        .unwrap();
        s.scene.environment.haze = Some(neoblender_ir::Haze {
            visibility: 14.,
            height: 3.,
            fog_visibility: 8.,
            fog_height: 0.2,
        });
        s.scene.environment.bloom = Some(neoblender_ir::BloomSettings {
            threshold: 0.4,
            strength: 0.6,
            radius: 0.5,
        });
        let frame = neoblender_kernel::evaluate_frame(&s.scene, 0.);
        let make = |w, h| CpuPreview::new(&s.scene, &frame, w, h, 5, 21, true).unwrap();
        let mut p = make(53, 31);
        let original = p.camera();
        let side = PreviewCamera {
            position: [2., -3., 0.5],
            lens_mm: 58.,
            ..original
        };
        let tris = p.ctx.cpu_tris().as_ptr();
        let edit = |p: &mut CpuPreview| {
            p.set_camera(Some(side)).unwrap();
            p.set_focus(Some((2.85, 0.7))).unwrap();
            p.set_filter(PreviewFilter::Guided).unwrap();
        };
        let image = |p: &mut CpuPreview| p.image(ViewTransform::AgX, 0.).unwrap().rgba;
        edit(&mut p);
        p.advance(2).unwrap();
        image(&mut p);
        for (w, h) in [(17, 11), (11, 17), (73, 47), (53, 31)] {
            if !p.ideal.is_empty() {
                assert!(p.fixed.contains(&true));
            }
            p.step(25).unwrap();
            assert!(p.resize(w, h).unwrap());
            assert_eq!(p.ctx.cpu_tris().as_ptr(), tris);
            assert_eq!((p.opts.width, p.opts.height, p.camera()), (w, h, side));
            assert_eq!(
                (p.samples(), p.partial_pixels(), p.filter),
                (0, 0, PreviewFilter::Guided)
            );
            assert!(p.fixed.is_empty() && p.resolved.iter().all(Option::is_none));
            assert!(p.image(ViewTransform::AgX, 0.).is_err());
            let mut reference = make(w, h);
            edit(&mut reference);
            assert!(p.cam == reference.cam);
            assert_eq!(p.focus_distance(w / 2, h / 2), reference.focus_distance(w / 2, h / 2));
            p.step(19).unwrap();
            p.advance(2).unwrap();
            reference.advance(2).unwrap();
            assert!(p.color == reference.color);
            for filter in [PreviewFilter::Off, PreviewFilter::Atrous, PreviewFilter::Guided] {
                p.set_filter(filter).unwrap();
                reference.set_filter(filter).unwrap();
                assert!(image(&mut p) == image(&mut reference));
            }
        }
        assert!(p.set_camera(None).unwrap());
        assert_eq!(p.camera(), original);
        assert!(!p.set_focus(Some((2.85, 0.7))).unwrap());
    }

    #[test]
    fn rejected_resize_preserves_progress_and_raw_resizing_freezes_auto_framing() {
        let mut s = neoblender_dsl::SceneSession::new();
        s.eval_script("part=box(1,1,1)", true).unwrap();
        let frame = neoblender_kernel::evaluate_frame(&s.scene, 0.);
        let make = |guides| CpuPreview::new(&s.scene, &frame, 27, 13, 3, 5, guides).unwrap();
        let (mut p, mut reference) = (make(true), make(true));
        p.set_filter(PreviewFilter::Off).unwrap();
        p.advance(1).unwrap();
        p.step(31).unwrap();
        assert!(!p.resize(27, 13).unwrap());
        for (w, h) in [(0, 4), (3, 4), (4, 3), (7000, 7000), (u32::MAX, u32::MAX)] {
            assert!(p.resize(w, h).is_err());
            assert_eq!((p.samples(), p.partial_pixels()), (1, 31));
        }
        p.advance(2).unwrap();
        reference.advance(3).unwrap();
        assert!(p.color == reference.color && p.guides.normal == reference.guides.normal);
        let mut raw = make(false);
        let camera = raw.camera();
        assert!(raw.resize(1, 1).unwrap());
        assert_eq!(raw.step(1).unwrap(), 0);
        assert_eq!(raw.image(ViewTransform::Standard, 0.).unwrap().rgba.len(), 4);
        assert!(raw.resize(13, 27).unwrap());
        assert_eq!(raw.camera(), camera);
        assert!(raw.guides.albedo.is_empty() && raw.guides.normal.is_empty());
        assert!(raw.set_filter(PreviewFilter::Guided).is_err());
    }

    #[test]
    fn camera_edits_reuse_geometry_and_match_rebuilt_background_haze_and_dof() {
        let mut s = neoblender_dsl::SceneSession::new();
        s.eval_script(
            r#"orb=sphere(.45,16,10) | mat("clear_glass",roughness=.01)
block=box(.6,.3,.6) | move(.72,.5,.2) | mat("gold")
cam("view",pos=(0,-4,0),target=(0,0,0),lens=42,dof_fstop=.7)"#,
            true,
        )
        .unwrap();
        let mut scene = s.scene;
        scene.environment.haze = Some(neoblender_ir::Haze {
            visibility: 23.,
            height: 8.,
            fog_visibility: 12.,
            fog_height: 0.4,
        });
        scene
            .images
            .insert("plate", 2, 1, vec![255, 0, 0, 255, 0, 0, 255, 255])
            .unwrap();
        scene.environment.camera_background_map = Some(neoblender_ir::ImageMap {
            path: "plate".into(),
            transform: [1., 0., 0., 0., 1., 0., 0., 0., 1.],
            wrap_s: 1001,
            wrap_t: 1001,
            flip_y: false,
            srgb: true,
            channel: 0,
            uv_set: 0,
            nearest: false,
        });
        let make = |scene: &Scene| {
            let frame = neoblender_kernel::evaluate_frame(scene, 0.);
            let mut p = CpuPreview::new(scene, &frame, 45, 27, 5, 93, true).unwrap();
            p.set_filter(PreviewFilter::Guided).unwrap();
            p
        };
        let mut p = make(&scene);
        let original = p.camera();
        let tris = p.ctx.cpu_tris().as_ptr();
        assert!(p.post.is_some() && p.ctx.camera_background_map.is_some());
        p.advance(2).unwrap();
        p.image(ViewTransform::AgX, 0.).unwrap();
        let side = PreviewCamera {
            position: [2.6, -1.8, 1.],
            target: [0.2, 0., 0.],
            up: [0., 1., 2.],
            lens_mm: 58.5,
            sensor_width_mm: 44.,
        };
        let top = PreviewCamera {
            position: [0., 0., 3.],
            ..original
        };
        for next in [Some(side), Some(top), None] {
            if next == Some(top) {
                // The next edit must keep this explicit focus, even when the
                // camera points straight down and needs a fallback up vector.
                p.set_focus(Some((1.75, 0.45))).unwrap();
                scene.cameras[0].dof_fstop = Some(0.45);
                scene.cameras[0].dof_focus_dist = Some(1.75);
            }
            p.step(55).unwrap();
            assert!(p.set_camera(next).unwrap());
            assert_eq!((p.samples(), p.partial_pixels()), (0, 0));
            assert!(p.resolved.iter().all(Option::is_none) && p.fixed.is_empty());
            assert_eq!(p.ctx.cpu_tris().as_ptr(), tris);
            let expected = next.unwrap_or(original);
            assert_eq!(p.camera(), expected);
            let c = &mut scene.cameras[0];
            c.position = expected.position;
            c.target = expected.target;
            c.up = expected.up;
            c.lens_mm = expected.lens_mm;
            c.sensor_width_mm = expected.sensor_width_mm;
            let mut reference = make(&scene);
            assert!(p.cam == reference.cam);
            assert_eq!(p.ctx.pixel_spread, reference.ctx.pixel_spread);
            assert_eq!(p.ctx.camera_basis, reference.ctx.camera_basis);
            assert_eq!(p.focus_distance(22, 13), reference.focus_distance(22, 13));
            p.step(51).unwrap();
            p.advance(2).unwrap();
            reference.advance(2).unwrap();
            assert!(p.color == reference.color);
            let image = |p: &mut CpuPreview| p.image(ViewTransform::AgX, 0.).unwrap().rgba;
            assert!(image(&mut p) == image(&mut reference));
        }
    }

    #[test]
    fn invalid_or_equivalent_camera_preserves_the_partial_pass() {
        let mut s = neoblender_dsl::SceneSession::new();
        s.eval_script(
            "part=box(1,1,1)\ncam(\"view\",pos=(0,-4,0),target=(0,0,0),lens=42)",
            true,
        )
        .unwrap();
        let frame = neoblender_kernel::evaluate_frame(&s.scene, 0.);
        let make = || CpuPreview::new(&s.scene, &frame, 31, 17, 3, 5, false).unwrap();
        let (mut p, mut reference) = (make(), make());
        let initial = p.camera();
        p.advance(1).unwrap();
        p.step(41).unwrap();
        for bad in [
            PreviewCamera {
                position: initial.target,
                ..initial
            },
            PreviewCamera {
                target: [f64::NAN, 0., 0.],
                ..initial
            },
            PreviewCamera { up: [0.; 3], ..initial },
            PreviewCamera {
                position: [f64::MAX, 0., 0.],
                ..initial
            },
            PreviewCamera { lens_mm: 0., ..initial },
            PreviewCamera {
                sensor_width_mm: f64::INFINITY,
                ..initial
            },
        ] {
            assert!(p.set_camera(Some(bad)).is_err());
            assert_eq!(p.camera(), initial);
        }
        let equivalent = PreviewCamera {
            target: [0., 1., 0.],
            lens_mm: 84.,
            sensor_width_mm: 72.,
            ..initial
        };
        assert!(!p.set_camera(Some(equivalent)).unwrap());
        assert_eq!(p.camera(), equivalent);
        assert_eq!((p.samples(), p.partial_pixels()), (1, 41));
        p.advance(2).unwrap();
        reference.advance(3).unwrap();
        assert_eq!(p.color, reference.color);
        p.set_focus(Some((4., 1.))).unwrap();
        assert_eq!(p.cam.aperture, 0.042);
        assert!(p.set_camera(None).unwrap());
        assert_eq!(p.cam.aperture, 0.021);
    }

    #[test]
    fn focus_distance_picks_visible_axial_depth_even_off_axis_and_mid_pass() {
        let mut s = neoblender_dsl::SceneSession::new();
        s.eval_script(
            r#"
cover=box(6,.1,6) | move(0,-2,0)
ray_visibility("cover",camera=false)
hole=box(6,.1,6) | move(0,-1,0) | mat("matte_white",alpha=0)
pane=box(2,.2,1) | mat("clear_glass",alpha=.4)
cam("hero",pos=(0,-4,0),target=(0,0,0),lens=36,dof_fstop=.1,dof_focus=.2)
"#,
            true,
        )
        .unwrap();
        let frame = neoblender_kernel::evaluate_frame(&s.scene, 0.);
        let mut p = CpuPreview::new(&s.scene, &frame, 81, 41, 4, 3, false).unwrap();
        assert_eq!(p.focus_distance(0, 0).unwrap(), None);
        p.step(83).unwrap();
        for x in [f64::NAN, f64::INFINITY, -0.001, 1.001] {
            assert!(p.focus_distance_at(x, 0.5).is_err());
            assert!(p.focus_distance_at(0.5, x).is_err());
        }
        assert_eq!(p.focus_distance_at(0., 1.).unwrap(), None);
        for x in [23, 40, 57] {
            let depth = p.focus_distance(x, 20).unwrap().unwrap();
            assert_eq!(p.focus_distance_at((x as f64 + 0.5) / 81., 0.5).unwrap(), Some(depth));
            assert!((depth - 3.9).abs() < 1e-4, "{x}: {depth}");
        }
        for (x, y) in [(81, 0), (0, 41), (u32::MAX, u32::MAX)] {
            assert!(p.focus_distance(x, y).is_err());
        }
        assert_eq!((p.samples(), p.partial_pixels()), (0, 83));
    }

    #[test]
    fn refocusing_animated_mm_lens_matches_fresh_passes_and_guides() {
        let mut s = neoblender_dsl::SceneSession::new();
        s.eval_script(
            r##"units("mm")
env("solid",color=#526498,strength=1.7)
orb=sphere(260,16,10) | mat("clear_glass",roughness=.01)
cam("hero",pos=(0,-4000,0),target=(0,0,0),lens=27)
anim_cam("hero",0..4,lens=(32,64),ease="linear")
"##,
            true,
        )
        .unwrap();
        let mut frame = neoblender_kernel::evaluate_frame(&s.scene, 2.5);
        let make = |frame: &EvaluatedFrame| CpuPreview::new(&s.scene, frame, 81, 59, 5, 171, true).unwrap();
        let mut p = make(&frame);
        let mut pinhole = make(&frame);
        assert!(!p.set_focus(None).unwrap());
        p.advance(2).unwrap();
        for filter in [PreviewFilter::Off, PreviewFilter::Atrous, PreviewFilter::Guided] {
            p.set_filter(filter).unwrap();
            p.image(ViewTransform::AgX, 0.).unwrap();
        }
        assert!(p.resolved.iter().all(Option::is_some));
        if !p.ideal.is_empty() {
            assert!(p.fixed.contains(&true));
        }
        assert!(p.world.as_ref().unwrap().at(0).is_some());
        assert!(p.set_focus(Some((900., 0.5))).unwrap());
        assert_eq!((p.cam.aperture, p.cam.focus), (52., 900.));
        assert!(p.fixed.is_empty() && p.resolved.iter().all(Option::is_none));
        assert_eq!(p.filter, PreviewFilter::Guided);
        assert!(p.image(ViewTransform::AgX, 0.).is_err());
        frame.camera_optics.focus_distance = Some(900.);
        frame.camera_optics.fstop = Some(0.5);
        let mut fresh = make(&frame);
        fresh.set_filter(PreviewFilter::Guided).unwrap();
        let compare = |p: &mut CpuPreview, reference: &mut CpuPreview| {
            assert_eq!((p.samples(), p.partial_pixels()), (0, 0));
            p.step(93).unwrap();
            p.advance(3).unwrap();
            reference.advance(3).unwrap();
            assert!(p.color == reference.color);
            assert!(p.guides.albedo == reference.guides.albedo);
            assert!(p.guides.normal == reference.guides.normal);
            let image = |p: &mut CpuPreview| p.image(ViewTransform::AgX, 0.).unwrap().rgba;
            assert_eq!(image(p), image(reference));
        };
        compare(&mut p, &mut fresh);
        // An equivalent f32 plane and aperture keep a partial pass. Switching
        // back to pinhole must discard its prefix and all prior world sums.
        p.step(173).unwrap();
        assert!(!p.set_focus(Some((900.000001, 0.500000001))).unwrap());
        assert_eq!((p.samples(), p.partial_pixels()), (3, 173));
        assert!(p.set_focus(None).unwrap());
        pinhole.set_filter(PreviewFilter::Guided).unwrap();
        compare(&mut p, &mut pinhole);
    }

    #[test]
    fn invalid_focus_preserves_default_camera_and_partial_progress() {
        let mut s = neoblender_dsl::SceneSession::new();
        s.eval_script("part=box(.03,.02,.01)", true).unwrap();
        let frame = neoblender_kernel::evaluate_frame(&s.scene, 0.);
        let make = || CpuPreview::new(&s.scene, &frame, 23, 13, 4, 8, false).unwrap();
        let (mut p, mut reference) = (make(), make());
        for preview in [&mut p, &mut reference] {
            assert!(preview.set_focus(Some((0.025, 2.))).unwrap());
            assert_eq!((preview.cam.aperture, preview.cam.focus), (0.0125, 0.025));
        }
        p.advance(1).unwrap();
        p.step(29).unwrap();
        for bad in [0., -1., f64::NAN, f64::INFINITY, f64::MAX, f64::MIN_POSITIVE] {
            assert!(p.set_focus(Some((bad, 2.))).is_err());
            assert!(p.set_focus(Some((1., bad))).is_err());
        }
        assert!(p.set_focus(Some((1., 0.099999999))).is_err());
        assert!(!p.set_focus(Some((0.025, 2.))).unwrap());
        assert_eq!((p.samples(), p.partial_pixels()), (1, 29));
        p.advance(2).unwrap();
        reference.advance(3).unwrap();
        assert_eq!(p.color, reference.color);
    }

    #[test]
    fn preview_matches_still_at_every_checkpoint_and_keeps_its_own_film() {
        let mut session = neoblender_dsl::SceneSession::new();
        session
            .eval_script(
                concat!(
                    include_str!("../../../../examples/02_studio_product_turntable.nb"),
                    "\nlook(\"cinema\")"
                ),
                true,
            )
            .unwrap();
        let mut scene = session.scene;
        scene.environment.haze = Some(neoblender_ir::Haze {
            visibility: 72.,
            height: 15.,
            fog_visibility: 20.,
            fog_height: 0.25,
        });
        scene.environment.bloom = Some(neoblender_ir::BloomSettings {
            threshold: 0.65,
            strength: 0.25,
            radius: 0.4,
        });
        let frame = neoblender_kernel::evaluate_frame(&scene, 26.125);
        let (w, h) = (43, 27);
        let mut p = CpuPreview::new(&scene, &frame, w, h, 12, 42, false).unwrap();
        assert!(p.guides.albedo.is_empty() && p.guides.normal.is_empty());
        assert!(p.set_filter(PreviewFilter::Guided).is_err());
        assert!(p.image(ViewTransform::AgX, 0.).is_err());
        assert!(p.advance(0).is_err());
        assert!(CpuPreview::new(&scene, &frame, 0, h, 12, 42, false).is_err());
        assert!(CpuPreview::new(&scene, &frame, u32::MAX, u32::MAX, 12, 42, false).is_err());
        for samples in [1, 3, 4, 8] {
            assert_eq!(p.advance(samples - p.samples()).unwrap(), samples);
            assert!(p.resolved.iter().all(Option::is_none));
            for (view, exposure) in [(ViewTransform::AgX, 0.), (ViewTransform::Standard, -0.75)] {
                let opts = PathTraceOptions {
                    width: w,
                    height: h,
                    samples,
                    view,
                    exposure,
                    denoise: false,
                    device: RenderDevice::Cpu,
                    ..Default::default()
                };
                let reference = render_pathtrace(&scene, &frame, &opts);
                let image = p.image(view, exposure).unwrap();
                assert_eq!(image.rgba, reference.rgba);
                assert_eq!(p.samples(), samples);
            }
        }
        let finished = p.image(ViewTransform::AgX, 0.).unwrap();
        assert!(p.image(ViewTransform::AgX, f32::INFINITY).is_err());
        assert!(p.advance(u32::MAX).is_err());
        assert_eq!(p.samples(), 8);
        assert_eq!(finished.rgba, p.image(ViewTransform::AgX, 0.).unwrap().rgba);
    }

    #[test]
    fn fixed_guides_match_fresh_odd_and_even_resolves_including_a_raw_start() {
        let mut scene = neoblender_dsl::SceneSession::new();
        scene.eval_script(
            "floor = plane(8,8) | mat(\"matte_white\")\nball = sphere(0.7) | ground() | mat(\"clear_glass\", roughness=0.01)\ncam(\"cam\", pos=(0,-3,1), target=(0,0,0.7), lens=45)",
            true,
        ).unwrap();
        let scene = scene.scene;
        let frame = neoblender_kernel::evaluate_frame(&scene, 1.);
        let make = || CpuPreview::new(&scene, &frame, 41, 25, 6, 234, true).unwrap();
        let mut preview = make();
        preview.set_filter(PreviewFilter::Off).unwrap();
        preview.advance(1).unwrap();
        preview.image(ViewTransform::AgxThree, 0.).unwrap();
        assert!(preview.fixed.is_empty());
        for spp in [3, 4, 7, 11] {
            preview.advance(spp - preview.samples()).unwrap();
            let mut fresh = make();
            fresh.advance(spp).unwrap();
            assert_eq!(preview.color, fresh.color);
            let inv = 1. / spp as f32;
            let mut b = DenoiseBuffers {
                width: 41,
                height: 25,
                color: fresh.color.iter().map(|&v| scale(v, inv)).collect(),
                albedo: fresh.guides.albedo.clone(),
                normal: fresh.guides.normal.clone(),
                depth: vec![],
            };
            for idx in 0..b.color.len() {
                let (x, y) = fresh.cam.frame_xy(idx);
                if let Some((a, n)) = cpu_ideal_guide(&fresh.ctx, &fresh.cam, x, y, &fresh.ideal, spp as f32, None) {
                    b.albedo[idx] = a;
                    b.normal[idx] = n;
                }
                b.albedo[idx] = scale(b.albedo[idx], inv);
                b.normal[idx] = scale(b.normal[idx], inv);
            }
            preview.set_filter(PreviewFilter::Guided).unwrap();
            assert_eq!(preview.resolve(), crate::denoiser::denoise_guided(&b, spp));
            if !preview.ideal.is_empty() {
                assert!(preview.fixed.contains(&true) && preview.fixed.contains(&false));
            }
            preview.set_filter(PreviewFilter::Atrous).unwrap();
            assert_eq!(preview.resolve(), denoise_atrous(&b, 4));
        }
    }

    #[test]
    fn sliced_sampling_matches_full_passes_across_rows_and_filter_changes() {
        let mut s = neoblender_dsl::SceneSession::new();
        s.eval_script(
            include_str!("../../../../examples/02_studio_product_turntable.nb"),
            true,
        )
        .unwrap();
        let frame = neoblender_kernel::evaluate_frame(&s.scene, 26.125);
        for denoise in [true, false] {
            let make = || CpuPreview::new(&s.scene, &frame, 43, 21, 6, 1234, denoise).unwrap();
            let (mut p, mut reference) = (make(), make());
            let show = |p: &mut CpuPreview| p.image(ViewTransform::AgxThree, 0.);
            for budget in [1, 7, 42, 43, 91, 407, 903, u32::MAX] {
                let n = p.samples();
                while p.step(budget).unwrap() > 0 {
                    let offset = p.partial_pixels();
                    assert_eq!(p.samples(), n);
                    assert!(show(&mut p).is_err());
                    assert!(p.step(0).is_err());
                    assert!(p.advance(0).is_err());
                    if n > 0 {
                        assert!(p.advance(u32::MAX).is_err());
                    }
                    assert_eq!(p.partial_pixels(), offset);
                }
                assert_eq!(p.partial_pixels(), 0);
                assert_eq!(p.samples(), reference.advance(1).unwrap());
                assert_eq!(show(&mut p).unwrap().rgba, show(&mut reference).unwrap().rgba);
            }
            assert_eq!(p.step(65).unwrap(), 838);
            if denoise {
                p.set_filter(PreviewFilter::Guided).unwrap();
                reference.set_filter(PreviewFilter::Guided).unwrap();
            }
            assert_eq!(p.advance(3).unwrap(), reference.advance(3).unwrap());
            assert_eq!(p.color, reference.color);
            assert_eq!(p.guides.albedo, reference.guides.albedo);
            assert_eq!(p.guides.normal, reference.guides.normal);
            assert_eq!(show(&mut p).unwrap().rgba, show(&mut reference).unwrap().rgba);
        }
    }

    #[test]
    fn lens_reconstruction_survives_partial_steps_but_not_a_camera_change() {
        let mut session = neoblender_dsl::SceneSession::new();
        session
            .eval_script(
                r#"units("mm")
subject=sphere(440,24,12) | mat("chrome")
strip=box(150,10,500) | move(240,300,0) | mat("emissive_cyan")
cam("hero",pos=(0,-1700,0),target=(0,0,0),lens=65,dof_fstop=.6,dof_focus=750)"#,
                true,
            )
            .unwrap();
        let scene = &session.scene;
        let mut p = preview_at(scene, 0., 73, 47);
        p.set_filter(PreviewFilter::Off).unwrap();
        p.step(355).unwrap();
        p.step(290).unwrap();
        p.advance(2).unwrap();
        let radii = p.lens.radius.clone();
        assert!(radii.iter().any(|&q| q > 40 && q != 255));
        let raw = p.resolve();
        let mut reference = preview_at(scene, 0., 73, 47);
        reference.advance(2).unwrap();
        assert_eq!(radii, reference.lens.radius);
        for f in [PreviewFilter::Guided, PreviewFilter::Atrous] {
            p.set_filter(f).unwrap();
            reference.set_filter(f).unwrap();
            assert_eq!(p.resolve(), reference.resolve());
        }
        p.set_filter(PreviewFilter::Off).unwrap();
        assert_eq!(p.resolve(), raw);
        assert_eq!(p.lens.radius, radii);
        p.set_focus(None).unwrap();
        assert!(p.lens.radius.is_empty());
        p.advance(2).unwrap();
        p.set_focus(Some((750., 0.6))).unwrap();
        assert!(p.lens.radius.iter().all(|&q| q == 255));
        p.advance(2).unwrap();
        assert_eq!(p.lens.radius, radii);
        p.resize(41, 27).unwrap();
        assert_eq!(p.lens.radius, vec![255; 41 * 27]);
    }

    #[test]
    fn empty_tile_prefix_advances_once_across_steps_and_complete_passes() {
        for env in ["env(\"solid\",color=#526498,strength=1.7)", "env(\"sunset\")"] {
            let mut s = neoblender_dsl::SceneSession::new();
            s.eval_script(
                &format!(
                    r#"{env}
subject=sphere(.24,16,10) | mat("clear_glass")
cam("hero",pos=(0,-4,1),target=(0,0,0),lens=50,dof_fstop=.7,dof_focus=2.2)
"#
                ),
                true,
            )
            .unwrap();
            let frame = neoblender_kernel::evaluate_frame(&s.scene, 0.);
            for denoise in [false, true] {
                let make = || CpuPreview::new(&s.scene, &frame, 81, 59, 5, 171, denoise).unwrap();
                let (mut fast, mut slow) = (make(), make());
                assert!(fast.world.as_ref().unwrap().at(0).is_some());
                slow.world = None;
                for spp in [1, 2, 6, 7, 13] {
                    assert!(fast.step(1).unwrap() > 0);
                    assert!(fast.step(80).unwrap() > 0);
                    assert!(fast.step(321).unwrap() > 0);
                    fast.advance(spp - fast.samples()).unwrap();
                    slow.advance(spp - slow.samples()).unwrap();
                    let view = |p: &mut CpuPreview| p.image(ViewTransform::AgxThree, 0.).unwrap().rgba;
                    assert!(fast.color == slow.color);
                    assert!(fast.guides.albedo == slow.guides.albedo);
                    assert!(fast.guides.normal == slow.guides.normal);
                    assert!(view(&mut fast) == view(&mut slow));
                    assert!(fast.fixed == slow.fixed);
                }
            }
        }
    }

    #[test]
    fn denoised_display_never_feeds_back_into_the_next_pass() {
        let mut session = neoblender_dsl::SceneSession::new();
        session
            .eval_script(
                include_str!("../../../../examples/02_studio_product_turntable.nb"),
                true,
            )
            .unwrap();
        let scene = session.scene;
        let frame = neoblender_kernel::evaluate_frame(&scene, 33.);
        let view = || CpuPreview::new(&scene, &frame, 37, 19, 5, 729, true).unwrap();
        let mut a = view();
        let mut b = view();
        drop(scene);
        a.advance(2).unwrap();
        let old = a.image(ViewTransform::Standard, 0.5).unwrap();
        a.set_filter(PreviewFilter::Guided).unwrap();
        assert!(a.resolved[a.filter as usize].is_none());
        let clean = a.image(ViewTransform::Standard, 0.5).unwrap();
        assert_ne!(clean.rgba, old.rgba);
        a.set_filter(PreviewFilter::Guided).unwrap();
        assert!(a.resolved[a.filter as usize].is_some());
        a.set_filter(PreviewFilter::Off).unwrap();
        assert_ne!(a.image(ViewTransform::Standard, 0.5).unwrap().rgba, clean.rgba);
        a.set_filter(PreviewFilter::Atrous).unwrap();
        assert!(a.resolved.iter().all(Option::is_some));
        assert_eq!(a.image(ViewTransform::Standard, 0.5).unwrap().rgba, old.rgba);
        a.set_filter(PreviewFilter::Guided).unwrap();
        a.advance(5).unwrap();
        assert!(a.resolved.iter().all(Option::is_none));
        b.advance(7).unwrap();
        b.set_filter(PreviewFilter::Guided).unwrap();
        let img = |p: &mut CpuPreview| p.image(ViewTransform::AgX, 0.).unwrap().rgba;
        assert_eq!(img(&mut a), img(&mut b));
        assert_eq!(a.color, b.color);
        assert_eq!(a.guides.albedo, b.guides.albedo);
        assert_eq!(a.guides.normal, b.guides.normal);
    }
}
