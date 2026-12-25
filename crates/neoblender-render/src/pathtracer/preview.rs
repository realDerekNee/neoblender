//! Progressive rendering of one evaluated frame from its authored camera.
use super::*;

/// Display filter for a progressive film. Changing it preserves all samples.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreviewFilter {
    Off,
    Atrous,
    Guided,
}

/// A fixed-camera CPU still that accumulates additional samples on demand.
/// Unlike [`Progressive`], this owns its film and can return a display
/// image, including the scene's atmosphere, bloom and lens settings.
/// It takes uniform samples and optionally uses the built-in A-Trous filter.
/// It does not perform adaptive stopping or the liquid pilot passes.
pub struct CpuPreview {
    ctx: Ctx<'static>,
    cam: CpuCam,
    opts: PathTraceOptions,
    post: Option<crate::haze::CameraPost>,
    bloom: Option<neoblender_ir::BloomSettings>,
    look: Option<neoblender_ir::LookSettings>,
    mode: CpuGuideMode,
    filter: PreviewFilter,
    ideal: Vec<[f32; 4]>,
    color: Vec<[f32; 3]>,
    guides: CpuGuidePlanes,
    resolved: Option<Vec<[f32; 3]>>,
}

impl CpuPreview {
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
        let count = u64::from(width) * u64::from(height);
        if count == 0 || count > (isize::MAX as u64 / 36).min(u32::MAX as u64 / 4) {
            return Err("invalid preview dimensions".into());
        }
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
        let post = crate::haze::CameraPost::compute(scene, &ctx.env, ctx.cpu_tree().tree(), &rays, win);
        let cam = CpuCam {
            w: width,
            h: height,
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
        let mode = CpuGuideMode::for_render(&ctx, denoise);
        let ideal = ideal_guide_samples(&ctx.mats, mode);
        Ok(Self {
            ctx,
            cam,
            opts,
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
            color: vec![[0.; 3]; count as usize],
            guides: CpuGuidePlanes::new(count as usize, mode),
            resolved: None,
        })
    }

    /// Samples accumulated per pixel.
    pub fn samples(&self) -> u32 {
        self.opts.samples
    }

    /// Change the display filter without tracing or modifying the film.
    /// Create a preview with denoising enabled to collect the guides needed
    /// to switch between all three modes.
    pub fn set_filter(&mut self, filter: PreviewFilter) -> Result<(), String> {
        if filter != PreviewFilter::Off && !self.opts.denoise {
            return Err("filter needs a preview created with denoising enabled and dimensions at least 4x4".into());
        }
        if self.filter != filter {
            self.filter = filter;
            self.resolved = None;
        }
        Ok(())
    }

    /// Append a consecutive range of sample indices and return the total.
    /// Keep the running sums intact when resolving an intermediate image.
    pub fn advance(&mut self, samples: u32) -> Result<u32, String> {
        if samples == 0 {
            return Err("advance requires at least one sample".into());
        }
        let start = self.samples();
        let end = start.checked_add(samples).ok_or("preview sample count overflow")?;
        self.resolved = None;
        let (cam, ctx, mode, seed) = (&self.cam, &self.ctx, self.mode, self.opts.seed as u32);
        let span = cam.work_span();
        let chunks = self.color.len().div_ceil(span);
        self.color
            .par_chunks_mut(span)
            .zip(self.guides.chunks(span, chunks))
            .enumerate()
            .for_each(|(chunk, (pixels, mut guides))| {
                for (px, color) in pixels.iter_mut().enumerate() {
                    let (x, y) = cam.frame_xy(chunk * span + px);
                    let mut sum = *color;
                    let (mut a, mut n) = guides.as_ref().map_or(([0.; 3], [0.; 3]), |(a, n)| (a[px], n[px]));
                    for si in start..end {
                        let (mut sampler, o, d) = cam.ray(x, y, seed, si);
                        let mut split = GlassSplitSample::default();
                        let p = trace_path::<false>(ctx, o, d, &mut sampler, &mut split, mode);
                        sum = add(sum, p.l);
                        if guides.is_some() {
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
        self.opts.samples = end;
        Ok(end)
    }

    fn resolve(&self) -> Vec<[f32; 3]> {
        let samples = self.samples() as f32;
        let inv = 1. / samples;
        let average = |sums: &[[f32; 3]]| sums.iter().map(|&rgb| scale(rgb, inv)).collect::<Vec<_>>();
        let mut hdr = average(&self.color);
        if self.filter != PreviewFilter::Off {
            let mut albedo = average(&self.guides.albedo);
            let mut normal = average(&self.guides.normal);
            if !self.ideal.is_empty() {
                albedo
                    .par_iter_mut()
                    .zip(&mut normal)
                    .enumerate()
                    .for_each(|(idx, (a, n))| {
                        let (x, y) = self.cam.frame_xy(idx);
                        if let Some((ga, gn)) = cpu_ideal_guide(&self.ctx, &self.cam, x, y, &self.ideal, samples) {
                            *a = scale(ga, inv);
                            *n = scale(gn, inv);
                        }
                    });
            }
            let buffers = DenoiseBuffers {
                width: self.cam.w,
                height: self.cam.h,
                color: hdr,
                albedo,
                normal,
                depth: Vec::new(),
            };
            hdr = if self.filter == PreviewFilter::Guided {
                denoise_guided(&buffers, self.samples())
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
        if self.samples() == 0 {
            return Err("call advance() before displaying the preview".into());
        }
        if !exposure.is_finite() {
            return Err("exposure must be finite".into());
        }
        if self.resolved.is_none() {
            self.resolved = Some(self.resolve());
        }
        self.opts.view = view;
        self.opts.exposure = exposure;
        let mut img = to_image(&self.opts, self.cam.w, self.cam.h, self.resolved.as_ref().unwrap());
        if let Some(look) = &self.look {
            crate::look::apply_look(&mut img, look, self.opts.seed);
        }
        Ok(img)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
            assert!(p.resolved.is_none());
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
        assert!(a.resolved.is_none());
        let clean = a.image(ViewTransform::Standard, 0.5).unwrap();
        assert_ne!(clean.rgba, old.rgba);
        a.set_filter(PreviewFilter::Guided).unwrap();
        assert!(a.resolved.is_some());
        a.set_filter(PreviewFilter::Off).unwrap();
        assert_ne!(a.image(ViewTransform::Standard, 0.5).unwrap().rgba, clean.rgba);
        a.set_filter(PreviewFilter::Atrous).unwrap();
        assert_eq!(a.image(ViewTransform::Standard, 0.5).unwrap().rgba, old.rgba);
        a.set_filter(PreviewFilter::Guided).unwrap();
        a.advance(5).unwrap();
        b.advance(7).unwrap();
        b.set_filter(PreviewFilter::Guided).unwrap();
        let img = |p: &mut CpuPreview| p.image(ViewTransform::AgX, 0.).unwrap().rgba;
        assert_eq!(img(&mut a), img(&mut b));
        assert_eq!(a.color, b.color);
        assert_eq!(a.guides.albedo, b.guides.albedo);
        assert_eq!(a.guides.normal, b.guides.normal);
    }
}
