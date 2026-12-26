//! A local, light-independent contact matte below a cut-out. Only the
//! uncovered part of a camera pixel sees this virtual receiver. No new
//! geometry is introduced into lighting, reflections or the camera BVH.
use super::*;

/// Horizontal XY receiver for a CPU transparent still. The plane appears
/// only through the contact opacity that it contributes to the background.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub struct ContactShadow {
    z: f32,
    radius: f32,
    pub(super) opacity: f32,
}

// The public constructor excludes all non-finite floats.
impl Eq for ContactShadow {}

impl ContactShadow {
    /// Plane height and maximum occluder distance use world units. Opacity
    /// scales the matte between zero (invisible) and one (full occlusion).
    pub fn new(z: f32, radius: f32, opacity: f32) -> Result<Self, String> {
        if !z.is_finite() || !radius.is_finite() || radius <= 0. || !(0.0..=1.0).contains(&opacity) {
            return Err("contact shadow requires finite z, positive finite radius and opacity in 0..=1".into());
        }
        Ok(Self { z, radius, opacity })
    }

    pub(crate) fn parameters(self) -> [f32; 3] {
        [self.z, self.radius, self.opacity]
    }

    // A ray started just above z cannot hit a node outside this slab or
    // further than radius in either horizontal direction. Project the
    // resulting footprint onto the receiver, even for off-screen blockers.
    pub(super) fn footprint(self, node: &crate::bvh::BvhNode) -> Option<crate::bvh::BvhNode> {
        let (lo, hi, r) = (node.aabb_min, node.aabb_max, self.radius);
        if hi[2] < self.z || lo[2] > self.z + r {
            return None;
        }
        Some(crate::bvh::BvhNode {
            aabb_min: [lo[0] - r, lo[1] - r, self.z],
            aabb_max: [hi[0] + r, hi[1] + r, self.z],
            ..*node
        })
    }

    // Reuse the high bits above the original coverage byte. A fully
    // covered sample is never interpreted as an unoccluded receiver.
    pub(super) fn trace(self, ctx: &Ctx, cam: &CpuCam, seed: u32, spp: u32, film: &mut [u32]) {
        let tiles = Tiles::contact(ctx.cpu_tree().tree(), cam, self);
        self.trace_pixels(ctx, cam, seed, spp, film, tiles.as_ref());
    }

    fn trace_pixels(self, ctx: &Ctx, cam: &CpuCam, seed: u32, spp: u32, film: &mut [u32], tiles: Option<&Tiles>) {
        let count = spp.max(16);
        let trace = CpuTrace::new(ctx);
        let bvh = trace.bvh;
        let materials = trace.shadow;
        film.par_iter_mut().enumerate().for_each(|(i, packed)| {
            let alpha = *packed & 255;
            *packed = alpha;
            if alpha == 255 || tiles.is_some_and(|t| t.empty(i)) {
                return;
            }
            let (x, y) = cam.frame_xy(i);
            let mut blocked = 0.;
            let mut misses = 0u32;
            for si in 0..count {
                let (mut sampler, eye, ray) = cam.ray(x, y, seed, si);
                if alpha != 0 {
                    // At partial coverage, condition the estimate on a
                    // camera miss. Reuse the same lens and cut-out events.
                    let mut hit = Visibility(false);
                    trace_recorded::<false>(
                        &trace,
                        eye,
                        ray,
                        &mut sampler,
                        &mut GlassSplitSample::default(),
                        CpuGuideMode::Off,
                        &mut hit,
                    );
                    if hit.0 {
                        continue;
                    }
                }
                misses += 1;
                if eye[2] <= self.z || ray[2] >= 0. {
                    continue;
                }
                let depth = (self.z - eye[2]) / ray[2];
                let mut origin = add(eye, scale(ray, depth));
                if !origin[0].is_finite() || !origin[1].is_finite() {
                    continue;
                }
                origin[2] = self.z;
                // Cosine-weighted hemisphere. For an opaque scene only
                // the nearest blocker matters. Integrate the distance
                // falloff exactly for these hits.
                let [u, v, t, _] = Sampler::new(x as u32, y as u32, seed ^ 0xc1e45d27, si).next4();
                let (dx, dy) = sample_disk(u, v);
                let d = [dx, dy, (1. - dx * dx - dy * dy).max(0.).sqrt()];
                if materials.is_none() {
                    let Some(hit) = intersect(bvh, origin, d, self.radius, u32::MAX) else {
                        continue;
                    };
                    if hit.t >= 1e-5 {
                        let range = hit.t / self.radius;
                        blocked += 1. - range * range;
                        continue;
                    }
                    // Near-origin intersections need the regular shadow
                    // self-hit rule. Another blocker may be behind them.
                }
                // For stacked cut-outs, use the transmittance along a
                // ray of length R sqrt(u). Each layer at distance d is
                // reached with probability 1 - (d/R)^2.
                let transmittance = shadow(
                    bvh,
                    materials,
                    origin,
                    d,
                    self.radius * t.sqrt(),
                    u32::MAX,
                    u32::MAX,
                    0,
                    ctx.transport.transparent,
                );
                blocked += 1. - transmittance;
            }
            if misses > 0 {
                let value = (blocked / misses as f32).clamp(0., 1.);
                *packed |= ((value * 65535.).round() as u32) << 8;
            }
        });
    }

    pub(super) fn composite(self, image: &mut ImageBuffer, film: &[u32], spp: u32, denoise: bool) {
        let w = image.width as usize;
        let scale = 4. / spp.max(16) as f32;
        // Build the range guide only after the RGB denoiser releases
        // its buffers. Re-read the raw estimates in the final pass.
        let tiles = denoise.then(|| Tiles::shadow_filter(film, w));
        let guide = tiles.as_ref().map(|active| {
            (0..film.len())
                .into_par_iter()
                .map(|i| {
                    if film[i] & 255 == 255 || active.empty(i) {
                        0
                    } else {
                        let value = filtered(film, w, i, scale, 0.02, |j| matte(film[j]));
                        (value * 65535.).round() as u16
                    }
                })
                .collect::<Vec<_>>()
        });
        image.rgba.par_chunks_exact_mut(4).enumerate().for_each(|(i, pixel)| {
            let alpha = film[i] & 255;
            if alpha == 255 {
                return;
            }
            let value = if let (Some(active), Some(guide)) = (&tiles, &guide) {
                if active.empty(i) {
                    over(pixel, alpha, 0.);
                    return;
                }
                filtered(film, w, i, scale, 0.01, |j| guide[j] as f32 * (1. / 65535.))
            } else {
                matte(film[i])
            };
            over(pixel, alpha, (self.opacity * value).clamp(0., 1.));
        });
    }
}

fn matte(packed: u32) -> f32 {
    (packed >> 8) as f32 * (1. / 65535.)
}

// Restrict the filter to the receiver. Weight differences relative to
// local sampling variance so sharp contact edges keep their contrast.
// The guide controls only the weights, never the final values.
fn filtered(film: &[u32], w: usize, i: usize, scale: f32, floor: f32, guide: impl Fn(usize) -> f32) -> f32 {
    let center = guide(i);
    let (x, y) = (i % w, i / w);
    let mut total = 0.;
    let mut weight = 0.;
    for row in y.saturating_sub(2)..=(y + 2).min(film.len() / w - 1) {
        let wy = [6., 4., 1.][y.abs_diff(row)];
        for col in x.saturating_sub(2)..=(x + 2).min(w - 1) {
            let j = row * w + col;
            let p = film[j];
            if p & 255 == 255 {
                continue;
            }
            let v = guide(j);
            let mean = (center + v) * 0.5;
            let variance = (floor + mean * (1. - mean)) * scale;
            let delta = center - v;
            let confidence = variance / (variance + delta * delta);
            let factor = [6., 4., 1.][x.abs_diff(col)] * wy * confidence;
            weight += factor;
            total += matte(p) * factor;
        }
    }
    total / weight
}

// Straight-alpha black under the subject. Preserve foreground RGB
// multiplied by coverage to within half a display level after rounding.
fn over(pixel: &mut [u8], alpha: u32, shade: f32) {
    let result = alpha + ((255 - alpha) as f32 * shade).round() as u32;
    if alpha == 0 {
        pixel[..3].fill(0);
    } else if result != alpha {
        for c in &mut pixel[..3] {
            *c = ((u32::from(*c) * alpha + result / 2) / result) as u8;
        }
    }
    pixel[3] = result as u8;
}

#[cfg(test)]
mod tests {
    use super::*;
    use neoblender_kernel::evaluate_frame;

    fn model(src: &str) -> Scene {
        let mut session = neoblender_dsl::SceneSession::new();
        session.eval_script(src, true).unwrap();
        session.scene
    }

    fn receiver() -> ContactShadow {
        ContactShadow::new(0., 1., 0.8).unwrap()
    }

    #[test]
    fn settings_and_unassociated_composition() {
        for (z, r, a) in [
            (f32::NAN, 1., 0.5),
            (0., f32::INFINITY, 1.),
            (0., 0., 1.),
            (0., -0.5, 1.),
            (0., 1., f32::NAN),
            (0., 1., 1.001),
            (0., 1., -0.01),
        ] {
            assert!(ContactShadow::new(z, r, a).is_err());
        }
        for alpha in 0..=255 {
            for shade in [0., 0.002, 0.25, 0.67, 0.999, 1.] {
                let original = [0u8, 113, 255, alpha as u8];
                let mut result = original;
                over(&mut result, alpha, shade);
                let a = u32::from(result[3]);
                assert!(a >= alpha);
                assert!((a as f32 - (alpha as f32 + shade * (255 - alpha) as f32)).abs() <= 0.501);
                for (v, c) in result[..3].iter().zip(original) {
                    assert!((u32::from(*v) * a).abs_diff(u32::from(c) * alpha) * 2 <= a);
                }
            }
        }
    }

    #[test]
    fn hidden_disc_matches_cosine_integral_and_respects_shadow_visibility() {
        let mut scene = model(
            r#"
disc = cyl(.6,.02,segs=128) | move(0,0,.31) | mat("matte_black")
ray_visibility("disc",camera=false)
cam("front",pos=(0,-2,2),target=(0,0,0),lens=48)
"#,
        );
        let opts = PathTraceOptions {
            width: 1001,
            height: 1001,
            samples: 8192,
            denoise: false,
            device: RenderDevice::Cpu,
            window: Some(PixelRect {
                x: 500,
                y: 500,
                w: 1,
                h: 1,
            }),
            ..Default::default()
        };
        let pixel = |scene: &Scene, background: FilmBackground| {
            background
                .render(scene, &evaluate_frame(scene, 0.), &opts)
                .unwrap()
                .0
                .get_pixel(0, 0)
        };
        assert_eq!(pixel(&scene, FilmBackground::Transparent), [0; 4]);
        for (height, radius) in [(0., 1.), (0., 0.5), (-0.1, 2.)] {
            let shadow = ContactShadow::new(height, radius, 0.8).unwrap();
            // Camera target is at z=0. Use only on-axis cases for the integral.
            let actual = pixel(&scene, FilmBackground::Contact(shadow));
            assert_eq!(actual[..3], [0; 3]);
            assert!(actual[3] > 0);
            if height == 0. {
                // For a centred disk the cosine measure is uniform in
                // sin^2(theta), up to u at the rim or the range cutoff.
                let f = (0.30 / radius).powi(2);
                let u = 0.8f32.min(1. - f);
                let target = (u + f * (1. - u).ln()) * 255. * 0.8;
                assert!((actual[3] as f32 - target).abs() <= 3., "{actual:?}, {target}");
            }
        }
        for shadow in [
            ContactShadow::new(0., 0.25, 1.).unwrap(),
            ContactShadow::new(0., 1., 0.).unwrap(),
            ContactShadow::new(3., 2., 1.).unwrap(),
        ] {
            assert_eq!(pixel(&scene, FilmBackground::Contact(shadow)), [0; 4]);
        }
        let id = scene.objects.keys().next().unwrap().clone();
        scene.ray_visibility.get_mut(&id).unwrap().shadow = false;
        assert_eq!(pixel(&scene, FilmBackground::Contact(receiver())), [0; 4]);
    }

    #[test]
    fn conservative_projection_matches_full_tracing_with_crops_and_offscreen_blocks() {
        // The right block is outside the still but its footprint reaches it.
        let base = r#"
left  = box(.4,.3,.15) | move(-.7,-.5,.2)
right = box(.4,.8,.2) | move(1.8,.2,.15)
high  = box(.1,.4,.7) | move(.2,.3,5.)
low   = box(.4,.5,.4) | move(-.7,-.2,-2.)
ray_visibility("right",camera=false)
"#;
        let mut scenes_with_empty = 0;
        let mut matte_seen = false;
        for (pos, aperture) in [
            ("0,-2,2", 0.),
            ("1,-2,2", 0.),
            ("-1.7,3,2", 0.),
            ("0,-2,-1", 0.),
            ("0,-2,2", 0.06),
        ] {
            let s = model(&format!("{base}cam(\"main\",pos=({pos}),target=(0,0,0),lens=44)\n"));
            let f = evaluate_frame(&s, 0.);
            for crop in [
                None,
                Some(PixelRect {
                    x: 23,
                    y: 21,
                    w: 71,
                    h: 38,
                }),
            ] {
                let opts = PathTraceOptions {
                    width: 113,
                    height: 87,
                    window: crop,
                    samples: 4,
                    device: RenderDevice::Cpu,
                    ..Default::default()
                };
                let win = Window::new(opts.width, opts.height, opts.window);
                let (ctx, rays, _, _) = prepare_still(&s, &f, &opts, true, true, |_, _| {});
                let cam = CpuCam::from_rays(win, &rays, aperture, 3.);
                let plane = ContactShadow::new(0., 0.45, 0.8).unwrap();
                let tiles = Tiles::contact(ctx.cpu_tree().tree(), &cam, plane);
                scenes_with_empty += usize::from(tiles.is_some());
                if aperture > 0. && crop.is_none() {
                    assert!(tiles.is_some());
                }
                // Include values left over from foreground colour dilation.
                let mut full = (0..win.w * win.h)
                    .map(|i| (5 << 8) | [0, 0, 0, 137, 255][i as usize % 5])
                    .collect::<Vec<_>>();
                let mut tiled = full.clone();
                plane.trace_pixels(&ctx, &cam, 25, 4, &mut full, None);
                plane.trace(&ctx, &cam, 25, 4, &mut tiled);
                assert!(full == tiled, "camera {pos}, aperture {aperture}, crop {crop:?}");
                if pos.ends_with("-1") {
                    assert!(full.iter().all(|n| *n < 256));
                }
                matte_seen |= full.iter().any(|n| *n >= 256);
            }
        }
        assert!(matte_seen && scenes_with_empty > 0);
    }

    #[test]
    fn shadow_visibility_is_independent_of_transparent_depth() {
        let mut body = String::new();
        for i in 0..12 {
            body.push_str(&format!(
                "sheet{i}=box(2,2,.01) | move(0,0,{})\nray_visibility(\"sheet{i}\",camera=false,shadow=false)\n",
                0.02 + 0.02 * i as f32
            ));
        }
        let cam = "cam(\"main\",pos=(0,-2,2),target=(0,0,0),lens=48)\n";
        let alpha = |extra: &str| {
            let scene = model(&format!("{body}{extra}{cam}"));
            FilmBackground::Contact(receiver())
                .render(
                    &scene,
                    &evaluate_frame(&scene, 0.),
                    &PathTraceOptions {
                        width: 111,
                        height: 111,
                        window: Some(PixelRect {
                            x: 55,
                            y: 55,
                            w: 1,
                            h: 1,
                        }),
                        samples: 2048,
                        denoise: false,
                        device: RenderDevice::Cpu,
                        ..Default::default()
                    },
                )
                .unwrap()
                .0
                .get_pixel(0, 0)[3]
        };
        assert_eq!(alpha(""), 0);
        let surface = |a| {
            format!(
            "slab=box(4,4,.004) | move(0,0,.28) | mat(\"matte_black\",alpha={a})\nray_visibility(\"slab\",camera=false)\n"
        )
        };
        let opaque = alpha(&surface(1.0));
        let partial = alpha(&surface(0.5));
        assert!(opaque > 100 && opaque < 180);
        // Two half-alpha faces transmit 1/4 of the light.
        assert!(
            (partial as f32 - 0.75 * opaque as f32).abs() < 4.,
            "{partial}, {opaque}"
        );
    }

    #[test]
    fn opaque_glass_is_unchanged_and_partial_edges_keep_foreground_energy() {
        let scene = model(
            r#"
ball=sphere(.54,32,16) | move(0,0,.54) | mat("clear_glass",alpha=1,transmission=.96)
cam("front",pos=(1,-3.4,1.5),target=(0,0,.4),lens=46)
"#,
        );
        let opts = PathTraceOptions {
            width: 71,
            height: 49,
            samples: 9,
            glass_samples: 17,
            denoise: false,
            device: RenderDevice::Cpu,
            ..Default::default()
        };
        let frame = evaluate_frame(&scene, 0.);
        let cut = FilmBackground::Transparent.render(&scene, &frame, &opts).unwrap().0;
        let base = FilmBackground::Contact(receiver());
        let shaded = base.render(&scene, &frame, &opts).unwrap().0;
        let (mut solid, mut partial, mut shadow) = (0, 0, 0);
        for (a, b) in cut.rgba.chunks_exact(4).zip(shaded.rgba.chunks_exact(4)) {
            assert!(b[3] >= a[3]);
            if a[3] == 255 {
                solid += 1;
                assert_eq!(a, b);
            } else if a[3] == 0 {
                assert_eq!(b[..3], [0; 3]);
                shadow += usize::from(b[3] > 0);
            } else {
                partial += usize::from(b[3] > a[3]);
                for i in 0..3 {
                    let x = u32::from(a[i]) * u32::from(a[3]);
                    let y = u32::from(b[i]) * u32::from(b[3]);
                    assert!(x.abs_diff(y) * 2 <= u32::from(b[3]));
                }
            }
        }
        assert!(solid > 50 && partial > 0 && shadow > 30, "{solid}, {partial}, {shadow}");
        let window = PixelRect {
            x: 12,
            y: 23,
            w: 43,
            h: 19,
        };
        let cropped = base
            .render(
                &scene,
                &frame,
                &PathTraceOptions {
                    window: Some(window),
                    ..opts
                },
            )
            .unwrap()
            .0;
        for y in 0..window.h {
            for x in 0..window.w {
                assert_eq!(cropped.get_pixel(x, y), shaded.get_pixel(x + window.x, y + window.y));
            }
        }
    }
}
