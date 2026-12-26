//! Extra CPU samples for directly visible transmissive surfaces. The
//! deterministic pinhole query is independent of the path samples. A rare
//! contribution cannot cause the pixel that produced it to change budget.

use super::{add, intersect, scale, CpuCam, Ctx, Hit};
use std::ops::Range;

/// A smooth specular guide uses the first geometric hit. The glass
/// budget and motion match use the first camera-visible one. Keep both
/// decisions from a single walk, including when a cutout hides the glass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) struct Targets(u8);

impl Targets {
    const GLASS: u8 = 1;
    const GUIDE: u8 = 2;

    fn glass(self) -> bool {
        self.0 & Self::GLASS != 0
    }
    pub fn guide(self) -> bool {
        self.0 & Self::GUIDE != 0
    }
}

#[inline]
pub(super) fn primary(ctx: &Ctx, cam: &CpuCam, i: usize) -> (Option<Hit>, Targets) {
    let (x, y) = cam.frame_xy(i);
    let dir = cam.dir(x as f32 + 0.5, y as f32 + 0.5);
    primary_ray(ctx, cam, dir)
}

/// Shared pinhole visibility rules for sample classification and focus picks.
#[inline]
pub(super) fn primary_ray(ctx: &Ctx, cam: &CpuCam, dir: [f32; 3]) -> (Option<Hit>, Targets) {
    let mut origin = cam.eye;
    let mut flags = Targets::default();
    let mut skip = u32::MAX;
    let mut distance = 0.;
    for layer in 0..=ctx.transport.transparent {
        let Some(mut hit) = intersect(ctx.bvh4(), origin, dir, f32::INFINITY, skip) else {
            break;
        };
        let tri = &ctx.cpu_tris()[hit.tri as usize];
        let material = &ctx.mats[tri.mat_idx as usize];
        if layer == 0 && super::wants_ideal_guide(material) {
            flags.0 |= Targets::GUIDE;
        }
        // A partial alpha layer is the first visible surface, with no
        // random draw. Skip camera-hidden and fully cut-out texels.
        if material.m.ray_hidden & neoblender_ir::RayVisibility::CAMERA == 0
            && material.alpha_pass(tri, Some([hit.u, hit.v])) < 1.
        {
            if material.m.transmission > 1e-4 {
                flags.0 |= Targets::GLASS;
            }
            hit.t += distance;
            return (Some(hit), flags);
        }
        skip = hit.tri;
        distance += hit.t;
        origin = add(origin, scale(dir, hit.t));
    }
    (None, flags)
}

/// For each shutter stratum the two ranges are slices of two independent
/// partitions of the full sample budget. Both sequences start at index 0.
pub(super) struct CpuSamples {
    pub base: Range<u32>,
    glass: Option<Range<u32>>,
    // Window-local decisions from temporal or adaptive sampling.
    observed: Option<Vec<Targets>>,
}

impl CpuSamples {
    pub fn still(ctx: &Ctx, spp: u32, glass_spp: u32) -> Self {
        Self::new(ctx, 0..spp, (glass_spp > spp).then_some(0..glass_spp))
    }

    pub fn new(ctx: &Ctx, base: Range<u32>, glass: Option<Range<u32>>) -> Self {
        let glass = glass.filter(|r| *r != base && ctx.mats.iter().any(|m| m.m.transmission > 1e-4));
        Self {
            base,
            glass,
            observed: None,
        }
    }

    /// Retain one byte per pixel when a later pass needs centre hits.
    pub fn observe(&mut self, ctx: &Ctx, pixels: usize) -> Option<&mut [Targets]> {
        if self.glass.is_none() && !ctx.mats.iter().any(super::wants_ideal_guide) {
            return None;
        }
        Some(self.observed.insert(vec![Targets::default(); pixels]))
    }

    #[inline]
    pub fn at(&self, ctx: &Ctx, cam: &CpuCam, i: usize) -> (Range<u32>, Option<Targets>) {
        let targets = self.observed.as_ref().map(|v| v[i]);
        if let Some(glass) = &self.glass {
            let t = targets.unwrap_or_else(|| primary(ctx, cam, i).1);
            let range = if t.glass() { glass } else { &self.base };
            return (range.clone(), Some(t));
        }
        (self.base.clone(), targets)
    }

    // Adaptive checks need to know which pixels must stay active. Keep
    // the same selection for guide generation after the final pass.
    pub fn prepare_adaptive(&mut self, ctx: &Ctx, cam: &CpuCam) {
        use rayon::prelude::*;
        if self.glass.is_some() && self.observed.is_none() {
            self.observed = Some(
                (0..cam.win.w as usize * cam.win.h as usize)
                    .into_par_iter()
                    .map(|i| primary(ctx, cam, i).1)
                    .collect(),
            );
        }
    }

    #[inline]
    pub fn extra(&self, i: usize) -> Option<u32> {
        let target = self.glass.as_ref()?.end;
        self.observed.as_ref()?[i].glass().then_some(target)
    }

    pub fn targets(&self, i: usize) -> Option<Targets> {
        self.observed.as_ref().map(|v| v[i])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pathtracer::*;
    use neoblender_kernel::evaluate_frame;

    fn fixture() -> Scene {
        let mut session = neoblender_dsl::SceneSession::new();
        session
            .eval_script(
                r#"
env("studio_softbox", strength=0.6)
vessel = sphere(.84, 24, 12) | mat("clear_glass", roughness=.1, transmission=.96)
plate = box(5, .12, 3) | move(0,1.5,0) | mat("gold")
light_area("key", pos=(2,-2,3), target=(0,0,0), size=(1.5,2), energy=75)
cam("hero", pos=(0,-3.6,0), target=(0,0,0), lens=42)
"#,
                true,
            )
            .unwrap();
        session.scene
    }

    fn options(samples: u32, glass_samples: u32) -> PathTraceOptions {
        PathTraceOptions {
            width: 45,
            height: 31,
            device: RenderDevice::Cpu,
            samples,
            glass_samples,
            denoise: false,
            ..Default::default()
        }
    }

    #[test]
    fn direct_glass_matches_uniform_samples_in_color_guides_and_light_layers() {
        let scene = fixture();
        let frame = evaluate_frame(&scene, 0.);
        let capture = |s, g| crate::render_hdr_grouped(&scene, &frame, &options(s, g), &Default::default()).unwrap();
        let lo = capture(3, 0);
        let hi = capture(10, 0);
        let mix = capture(3, 10);
        let (mut base, mut glass) = (0, 0);
        for i in 0..mix.raw.len() {
            let expected = if mix.raw[i] == hi.raw[i] && hi.raw[i] != lo.raw[i] {
                glass += 1;
                &hi
            } else if mix.raw[i] == lo.raw[i] && hi.raw[i] != lo.raw[i] {
                base += 1;
                &lo
            } else {
                assert_eq!(mix.raw[i], lo.raw[i]);
                assert_eq!(mix.raw[i], hi.raw[i]);
                continue;
            };
            assert_eq!(mix.albedo[i], expected.albedo[i]);
            assert_eq!(mix.normal[i], expected.normal[i]);
            assert_eq!(mix.depth[i], expected.depth[i]);
            for (light, layer) in &mix.groups {
                assert_eq!(layer[i], expected.groups[light][i]);
            }
        }
        let (w, h) = (mix.width as usize, mix.height as usize);
        assert!(glass > 100 && base > 100);
        assert_eq!(mix.raw[h / 2 * w + w / 2], hi.raw[h / 2 * w + w / 2]);
        assert_eq!(mix.raw[h / 2 * w + 2], lo.raw[h / 2 * w + 2]);
        assert_eq!(capture(3, 2).raw, lo.raw);
        let mut opts = options(3, 10);
        let full = render_pathtrace(&scene, &frame, &opts);
        let rect = PixelRect {
            x: 5,
            y: 9,
            w: 24,
            h: 7,
        };
        opts.window = Some(rect);
        assert_eq!(
            render_pathtrace(&scene, &frame, &opts).rgba,
            crate::region::crop(&full, rect).rgba
        );
    }

    #[test]
    fn temporal_visibility_matches_direct_and_adaptive_glass_budgets() {
        let scene = fixture();
        let frame = evaluate_frame(&scene, 0.);
        let opts = options(9, 17);
        let (ctx, rays, aperture, focus) = prepare_still(&scene, &frame, &opts, true, true, |_, _| {});
        let win = Window::full(opts.width, opts.height);
        let cam = CpuCam::from_rays(win, &rays, aperture, focus);
        let (width, height) = (opts.width as usize, opts.height as usize);
        let mut history = cpu_temporal::History::new(width, height);

        for extra in [0, opts.samples, opts.glass_samples] {
            let mut observed = CpuSamples::still(&ctx, opts.samples, extra);
            let mut direct = CpuSamples::still(&ctx, opts.samples, extra);
            history.observe(&scene, &frame, &ctx, &rays, (aperture, focus), &mut observed);
            assert_eq!(
                observed.observed.is_some(),
                extra > opts.samples || ctx.mats.iter().any(wants_ideal_guide)
            );
            let mut selected = 0;
            for y in 0..height {
                for x in 0..width {
                    let i = y * width + x;
                    let (range, selection) = observed.at(&ctx, &cam, i);
                    assert_eq!(range, direct.at(&ctx, &cam, i).0);
                    if let Some(flags) = selection {
                        let dir = cam.dir(x as f32 + 0.5, y as f32 + 0.5);
                        let center = intersect(ctx.bvh4(), cam.eye, dir, f32::INFINITY, u32::MAX);
                        assert_eq!(
                            flags.guide(),
                            center.is_some_and(|h| wants_ideal_guide(
                                &ctx.mats[ctx.cpu_tris()[h.tri as usize].mat_idx as usize]
                            ))
                        );
                    }
                    selected += usize::from(range.end > opts.samples);
                }
            }
            if extra > opts.samples {
                assert!((1..width * height).contains(&selected));
            }
            observed.prepare_adaptive(&ctx, &cam);
            direct.prepare_adaptive(&ctx, &cam);
            for i in 0..width * height {
                assert_eq!(observed.extra(i), direct.extra(i));
                if extra <= opts.samples {
                    assert_eq!(observed.extra(i), None);
                }
            }
        }
    }

    #[test]
    fn adaptive_does_not_retire_a_glass_pixel_before_its_requested_sample() {
        let scene = fixture();
        let frame = evaluate_frame(&scene, 0.);
        let opts = options(37, 50);
        let (ctx, rays, aperture, focus) = prepare_still(&scene, &frame, &opts, true, true, |_, _| {});
        let win = Window::full(opts.width, opts.height);
        let trace = |base, glass, adaptive| {
            render_cpu(
                &ctx,
                win,
                CpuSamples::still(&ctx, base, glass),
                17,
                rays.eye,
                rays.fwd,
                rays.right,
                rays.up,
                rays.half_w,
                rays.half_h,
                aperture,
                focus,
                adaptive,
                true,
                None,
            )
        };
        let uniform = trace(50, 0, None);
        let checks = crate::adaptive::Adaptive::new(37, 10., 4).unwrap();
        let early = trace(checks.first_check(), 0, None);
        let base = trace(37, 0, None);
        let adaptive = trace(37, 50, Some(checks));
        // The left edge contains only backdrop. Prove we actually took an
        // early exit there, even though the center needed all 50 samples.
        assert!((0..opts.height as usize).any(|y| {
            let i = y * opts.width as usize + 1;
            adaptive.0[i] == early.0[i] && early.0[i] != base.0[i]
        }));
        let mut count = 0;
        for (i, actual) in adaptive.0.iter().enumerate() {
            let (x, y) = (i % opts.width as usize, i / opts.width as usize);
            if (x as i32 - 22).abs() <= 3 && (y as i32 - 15).abs() <= 3 {
                assert_eq!(*actual, uniform.0[i]);
                assert_eq!(adaptive.1[i], uniform.1[i]);
                assert_eq!(adaptive.2[i], uniform.2[i]);
                count += 1;
            }
        }
        assert_eq!(count, 49);
    }

    #[test]
    fn guide_uses_first_geometry_and_budget_uses_visible_layer() {
        for (front, back, guide, glass) in [
            ("matte_white", "clear_glass", false, true),
            ("clear_glass", "matte_white", true, false),
            ("clear_glass", "clear_glass", true, true),
            ("matte_white", "matte_white", false, false),
        ] {
            let mut s = neoblender_dsl::SceneSession::new();
            s.eval_script(
                &format!(r#"cover=box(6,.1,6) | move(0,-1.5,0) | mat("{front}",roughness=.01)"#),
                true,
            )
            .unwrap();
            let id = s.scene.objects.keys().next().unwrap().clone();
            s.eval_script(
                &format!(
                    r#"
pane=box(6,.12,6) | mat("{back}",roughness=.01)
cam("hero",pos=(0,-4,0),target=(0,0,0),lens=40)
"#
                ),
                false,
            )
            .unwrap();
            s.scene.ray_visibility.insert(
                id,
                neoblender_ir::RayVisibility {
                    camera: false,
                    ..Default::default()
                },
            );
            let frame = evaluate_frame(&s.scene, 0.);
            let opts = options(3, 7);
            let (ctx, rays, aperture, focus) = prepare_still(&s.scene, &frame, &opts, true, true, |_, _| {});
            let cam = CpuCam::from_rays(Window::full(opts.width, opts.height), &rays, aperture, focus);
            let i = (opts.width * opts.height / 2) as usize;
            let (hit, flags) = primary(&ctx, &cam, i);
            assert!((hit.unwrap().t - 3.94).abs() < 1e-4);
            assert_eq!((flags.guide(), flags.glass()), (guide, glass));
            let (x, y) = cam.frame_xy(i);
            let sample = [[0.0, 0.0, 0.5, 0.5]];
            let expected = cpu_ideal_guide(&ctx, &cam, x, y, &sample, 3., None);
            assert_eq!(expected.is_some(), guide);
            assert_eq!(cpu_ideal_guide(&ctx, &cam, x, y, &sample, 3., Some(flags)), expected);
        }
    }

    #[test]
    fn camera_hidden_cover_cannot_mask_glass() {
        let mut s = neoblender_dsl::SceneSession::new();
        s.eval_script("cover = box(6,.1,6) | move(0,-1.5,0)", true).unwrap();
        let id = s.scene.objects.keys().next().unwrap().clone();
        s.eval_script(
            r#"
pane = box(6,.12,6) | mat("clear_glass",transmission=.98)
target = box(.25,.1,2) | move(.2,1,0) | mat("emissive_cyan")
cam("hero",pos=(0,-4,0),target=(0,0,0),lens=40)
"#,
            false,
        )
        .unwrap();
        let capture = |scene: &Scene, n, g| {
            let frame = evaluate_frame(scene, 0.);
            crate::render_hdr_grouped(scene, &frame, &options(n, g), &Default::default())
                .unwrap()
                .raw
        };
        assert_eq!(capture(&s.scene, 2, 5), capture(&s.scene, 2, 0));
        s.scene.ray_visibility.insert(
            id,
            neoblender_ir::RayVisibility {
                camera: false,
                ..Default::default()
            },
        );
        let expected = capture(&s.scene, 5, 0);
        assert_ne!(expected, capture(&s.scene, 2, 0));
        assert_eq!(expected, capture(&s.scene, 2, 5));
    }

    #[test]
    fn all_glass_motion_uses_the_same_shutter_indices_as_a_full_frame() {
        let mut session = neoblender_dsl::SceneSession::new();
        session
            .eval_script(
                r#"
timeline(fps=24, frames=4)
pane = box(10,.1,10) | mat("clear_glass", roughness=.12, transmission=.97)
target = box(.65,.2,1.4) | move(-.6,.7,0) | mat("emissive_cyan", emission_strength=3)
cam("hero", pos=(0,-3.2,0), target=(0,0,0), lens=45)
anim(target, 0..4, to_pos=(.8,.7,0), ease="linear")
"#,
                true,
            )
            .unwrap();
        let scene = &session.scene;
        let start = evaluate_frame(scene, 0.);
        let poses: Vec<_> = (1..=4).map(|i| evaluate_frame(scene, i as f64)).collect();
        let expose = |s, g| cpu_shutter::render(scene, &start, &poses, &options(s, g), None).0.rgba;
        for (base, full) in [(4, 9), (5, 7), (7, 8), (10, 11)] {
            let reference = expose(full, 0);
            assert_ne!(reference, expose(base, 0));
            assert_eq!(expose(base, full), reference);
        }
    }
}
