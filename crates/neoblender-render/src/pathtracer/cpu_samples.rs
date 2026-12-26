//! Extra CPU samples for directly visible transmissive surfaces. The
//! deterministic pinhole query is independent of the path samples. A rare
//! contribution cannot cause the pixel that produced it to change budget.

use super::{add, intersect, scale, CpuCam, Ctx, Hit};
use std::ops::Range;

fn sees_glass(ctx: &Ctx, cam: &CpuCam, x: usize, y: usize) -> bool {
    let dir = cam.dir(x as f32 + 0.5, y as f32 + 0.5);
    first_visible(ctx, cam.eye, dir).is_some_and(|hit| {
        let tri = &ctx.cpu_tris()[hit.tri as usize];
        ctx.mats[tri.mat_idx as usize].m.transmission > 1e-4
    })
}

#[inline]
pub(super) fn first_visible(ctx: &Ctx, mut origin: [f32; 3], dir: [f32; 3]) -> Option<Hit> {
    let mut skip = u32::MAX;
    let mut distance = 0.;
    for _ in 0..=ctx.transport.transparent {
        let mut hit = intersect(ctx.bvh4(), origin, dir, f32::INFINITY, skip)?;
        let tri = &ctx.cpu_tris()[hit.tri as usize];
        let material = &ctx.mats[tri.mat_idx as usize];
        // Honor camera visibility and fully cut-out texels. A partial
        // alpha layer is the first visible surface, with no random draw.
        if material.m.ray_hidden & neoblender_ir::RayVisibility::CAMERA == 0
            && material.alpha_pass(tri, Some([hit.u, hit.v])) < 1.
        {
            hit.t += distance;
            return Some(hit);
        }
        skip = hit.tri;
        distance += hit.t;
        origin = add(origin, scale(dir, hit.t));
    }
    None
}

/// For each shutter stratum the two ranges are slices of two independent
/// partitions of the full sample budget. Both sequences start at index 0.
pub(super) struct CpuSamples {
    pub base: Range<u32>,
    glass: Option<Range<u32>>,
}

impl CpuSamples {
    pub fn still(ctx: &Ctx, spp: u32, glass_spp: u32) -> Self {
        Self::new(ctx, 0..spp, (glass_spp > spp).then_some(0..glass_spp))
    }

    pub fn new(ctx: &Ctx, base: Range<u32>, glass: Option<Range<u32>>) -> Self {
        let glass = glass.filter(|r| *r != base && ctx.mats.iter().any(|m| m.m.transmission > 1e-4));
        Self { base, glass }
    }

    #[inline]
    pub fn at(&self, ctx: &Ctx, cam: &CpuCam, x: usize, y: usize) -> Range<u32> {
        if let Some(glass) = &self.glass {
            if sees_glass(ctx, cam, x, y) {
                return glass.clone();
            }
        }
        self.base.clone()
    }

    /// Adaptive checks can retire background pixels early. Selected pixels
    /// keep the requested deterministic sequence, even at a noisy edge.
    pub fn adaptive_mask(&self, ctx: &Ctx, cam: &CpuCam) -> Option<(Vec<bool>, u32)> {
        use rayon::prelude::*;
        let target = self.glass.as_ref()?.end;
        let mask = (0..cam.win.w as usize * cam.win.h as usize)
            .into_par_iter()
            .map(|i| {
                let (x, y) = cam.frame_xy(i);
                self.at(ctx, cam, x, y).end == target
            })
            .collect();
        Some((mask, target))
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
