//! What camera rays see on top of the traced image, for still renders: haze and ground fog, and the sun disc of a
//! physical sky. Applied to the linear image after the denoiser, before tone mapping.
//!
//! Per pixel, four camera rays (2 x 2 inside the pixel) find their first surface in the CPU BVH, built from the
//! same triangles every backend traces. Each ray's optical depth through two exponential layers over the ground
//! plane z = 0 ([`neoblender_ir::Haze`]: the haze and a ground fog) gives its transmittance T, and the pixel becomes
//! `L * mean(T) + mean((1 - T) * L_h)`, with L_h the world's radiance at the horizon in the ray's azimuth (the
//! physical sky, a preset or an HDRI alike), so distant surfaces fade into the sky behind them. A ray that misses
//! sees the world itself, whose sky already holds the haze: only the ground fog veils it.
//!
//! The sun disc of `env("sky")`: the sky map leaves the disc out and the sun light does all of the sun's lighting,
//! so the disc is added here for camera rays only (nothing is lit twice). Pixels around the sun's image take 4 x 4
//! rays; a ray that reaches the sky inside the disc adds the disc's radiance (the light's irradiance over its solid
//! angle, with limb darkening), dimmed by the ground fog.
//!
//! This runs on the CPU after the trace and the denoiser, so Metal, CUDA and CPU renders get the same fog and the
//! same sun from the same inputs, and the denoiser sees the clean image. Pinhole rays: depth of field is not
//! followed.
//!
//! Aerial haze for a place and time follows the design of angelo's "Sky and Sun" (call-me-sensei-app/angelo,
//! GPL-3.0); only the idea was borrowed, no angelo code. See THIRD_PARTY_NOTICES.md.

use crate::bvh::Bvh;
use crate::envmap::EnvMap;
use crate::pathtracer::Window;
use neoblender_ir::sky::KOSCHMIEDER;
use neoblender_ir::{EnvPreset, Environment, Haze, LightKind, Scene};
use rayon::prelude::*;
use std::f64::consts::TAU;

/// Antiderivative over height of an exponential layer of scale height `h` whose density is 1 at and below z = 0:
/// `z` below the ground, `h (1 - exp(-z / h))` above.
#[inline]
fn column(z: f64, h: f64) -> f64 {
    if z <= 0.0 {
        z
    } else {
        h * -(-z / h).exp_m1()
    }
}

/// Optical depth of a layer (extinction `sigma0` at z <= 0, scale height `h`) along a straight segment of length
/// `dist` from height `z0` to `z1`. Exact: the density integral over a straight line is the column integral over
/// height times `dist / |z1 - z0|`.
pub(crate) fn layer_depth(sigma0: f64, h: f64, z0: f64, z1: f64, dist: f64) -> f64 {
    if sigma0 <= 0.0 || dist <= 0.0 {
        return 0.0;
    }
    let dz = z1 - z0;
    let mean_density = if dz.abs() < 1e-4 * h {
        let zm = 0.5 * (z0 + z1);
        if zm <= 0.0 {
            1.0
        } else {
            (-zm / h).exp()
        }
    } else {
        (column(z1, h) - column(z0, h)) / dz
    };
    sigma0 * dist * mean_density
}

/// Optical depth of a layer from height `z0` along a ray with vertical direction component `dz` out to infinity
/// (a ray that sees the sky); infinite for rays that never climb.
pub(crate) fn layer_depth_to_sky(sigma0: f64, h: f64, z0: f64, dz: f64) -> f64 {
    if sigma0 <= 0.0 {
        return 0.0;
    }
    if dz <= 1e-6 {
        return f64::INFINITY;
    }
    sigma0 * (h - column(z0, h)) / dz
}

/// Pinhole camera of the render (the same rays the tracers start, through the pixel at film offsets).
pub(crate) struct CameraRays {
    pub eye: [f32; 3],
    pub fwd: [f32; 3],
    pub right: [f32; 3],
    pub up: [f32; 3],
    pub half_w: f32,
    pub half_h: f32,
}

/// The two layers as extinction at the ground and scale height.
#[derive(Clone, Copy)]
struct Layers {
    haze: (f64, f64),
    fog: (f64, f64),
}

impl Layers {
    fn new(h: &Haze) -> Self {
        let sigma = |v: f32| {
            if v > 0.0 && v.is_finite() {
                KOSCHMIEDER / v as f64
            } else {
                0.0
            }
        };
        Self {
            haze: (sigma(h.visibility), (h.height as f64).max(1e-3)),
            fog: (sigma(h.fog_visibility), (h.fog_height as f64).max(1e-3)),
        }
    }

    /// Transmittance from the eye at height `z0` to a surface at height `z1`, `dist` away.
    fn to_surface(&self, z0: f64, z1: f64, dist: f64) -> f64 {
        (-(layer_depth(self.haze.0, self.haze.1, z0, z1, dist) + layer_depth(self.fog.0, self.fog.1, z0, z1, dist)))
            .exp()
    }

    /// Transmittance toward the sky: the ground fog only (the sky's own radiance already holds the haze).
    fn to_sky(&self, z0: f64, dz: f64) -> f64 {
        (-layer_depth_to_sky(self.fog.0, self.fog.1, z0, dz)).exp()
    }
}

/// World radiance at the horizon by azimuth (degree bins), averaged over the first 3 degrees above it and over
/// +-5 degrees of azimuth, so the fog colour follows the sky smoothly (bright toward a low sun).
fn horizon_colours(map: &EnvMap) -> Vec<[f32; 3]> {
    const BINS: usize = 360;
    let raw: Vec<[f32; 3]> = (0..BINS)
        .map(|b| {
            let phi = (b as f64 + 0.5) / BINS as f64 * TAU;
            let mut acc = [0.0f32; 3];
            for el in [0.5f64, 1.5, 2.5] {
                let (s, c) = el.to_radians().sin_cos();
                let l = map.eval([(c * phi.cos()) as f32, (c * phi.sin()) as f32, s as f32]);
                for k in 0..3 {
                    acc[k] += l[k] / 3.0;
                }
            }
            acc
        })
        .collect();
    (0..BINS)
        .map(|b| {
            let mut acc = [0.0f32; 3];
            for o in 0..11 {
                let c = raw[(b + BINS + o - 5) % BINS];
                for k in 0..3 {
                    acc[k] += c[k] / 11.0;
                }
            }
            acc
        })
        .collect()
}

#[inline]
fn horizon_at(table: &[[f32; 3]], d: [f32; 3]) -> [f32; 3] {
    let phi = (d[1] as f64).atan2(d[0] as f64).rem_euclid(TAU);
    table[((phi / TAU * table.len() as f64) as usize).min(table.len() - 1)]
}

/// Per pixel transmittance and in-scattered light, ready to apply to the linear image.
pub(crate) struct HazeField {
    trans: Vec<f32>,
    add: Vec<[f32; 3]>,
}

/// Does this world ask for haze or ground fog at all?
pub(crate) fn haze_wanted(env: &Environment) -> bool {
    env.haze.as_ref().is_some_and(|h| {
        (h.visibility > 0.0 && h.visibility.is_finite()) || (h.fog_visibility > 0.0 && h.fog_visibility.is_finite())
    })
}

impl HazeField {
    /// `None` when no surface of the scene is far enough for the haze to change a pixel
    /// by 1/1024 (and there is no ground fog, which also veils the sky).
    fn compute(layers: Layers, map: &EnvMap, bvh: &Bvh, cam: &CameraRays, win: Window) -> Option<Self> {
        // Rays through the frame's pixels (`film_w x film_h`), buffers for the window's (a region render's).
        let (w, h) = (win.film_w, win.film_h);
        let eye = cam.eye.map(|v| v as f64);
        if layers.fog.0 <= 0.0 {
            let root = bvh.nodes.first()?;
            let (lo, hi) = (root.aabb_min, root.aabb_max);
            let mut far = 0.0f64;
            for k in 0..8 {
                let c = [
                    if k & 1 == 0 { lo[0] } else { hi[0] },
                    if k & 2 == 0 { lo[1] } else { hi[1] },
                    if k & 4 == 0 { lo[2] } else { hi[2] },
                ];
                let d2: f64 = (0..3).map(|i| (c[i] as f64 - eye[i]).powi(2)).sum();
                far = far.max(d2.sqrt());
            }
            let z_low = eye[2].min(lo[2] as f64);
            let worst = layer_depth(layers.haze.0, layers.haze.1, z_low, z_low, far);
            if 1.0 - (-worst).exp() < 1.0 / 1024.0 {
                return None;
            }
        }
        let table = horizon_colours(map);
        let (wu, hu) = (win.w as usize, win.h as usize);
        let mut trans = vec![1.0f32; wu * hu];
        let mut add = vec![[0.0f32; 3]; wu * hu];
        trans
            .par_chunks_mut(wu)
            .zip(add.par_chunks_mut(wu))
            .enumerate()
            .for_each(|(row, (trow, arow))| {
                let py = row + win.y as usize;
                for col in 0..wu {
                    let px = col + win.x as usize;
                    let (mut t_sum, mut a_sum) = (0.0f64, [0.0f64; 3]);
                    for (ox, oy) in [(0.25f32, 0.25f32), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)] {
                        let sx = (2.0 * (px as f32 + ox) / w as f32 - 1.0) * cam.half_w;
                        let sy = (1.0 - 2.0 * (py as f32 + oy) / h as f32) * cam.half_h;
                        let d: [f32; 3] = std::array::from_fn(|k| cam.fwd[k] + cam.right[k] * sx + cam.up[k] * sy);
                        let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                        let d = d.map(|v| v / l);
                        let t = match bvh.intersect(cam.eye, d, 1e-4, f32::INFINITY) {
                            Some(hit) => {
                                let z1 = eye[2] + hit.t as f64 * d[2] as f64;
                                layers.to_surface(eye[2], z1, hit.t as f64)
                            }
                            None => layers.to_sky(eye[2], d[2] as f64),
                        };
                        let lh = horizon_at(&table, d);
                        t_sum += t;
                        for k in 0..3 {
                            a_sum[k] += (1.0 - t) * lh[k] as f64;
                        }
                    }
                    trow[col] = (t_sum / 4.0) as f32;
                    arow[col] = a_sum.map(|v| (v / 4.0) as f32);
                }
            });
        Some(Self { trans, add })
    }

    /// `L * T + in-scatter`, in place on the linear (pre tone mapping) image.
    pub(crate) fn apply(&self, img: &mut [[f32; 3]]) {
        img.par_iter_mut()
            .zip(self.trans.par_iter().zip(self.add.par_iter()))
            .for_each(|(p, (&t, a))| {
                for k in 0..3 {
                    p[k] = p[k] * t + a[k];
                }
            });
    }
}

/// Limb darkening of the sun's disc, linear law `I(mu) / I(centre) = 1 - LIMB_U (1 - mu)` (about 0.6 in visible light).
const LIMB_U: f32 = 0.6;

#[inline]
fn norm3(v: [f32; 3]) -> [f32; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-20);
    v.map(|c| c / l)
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// The sun disc of an `env("sky")` world as camera rays see it.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SunDisc {
    dir: [f32; 3],
    cos_r: f32,
    sin_r: f32,
    /// Radiance at the disc's centre: the sun light's irradiance over the disc's solid angle, scaled so the
    /// limb-darkened disc integrates back to that irradiance.
    centre: [f32; 3],
}

impl SunDisc {
    /// The disc of the sun light the sky follows (the one whose direction is the sky's sun), its size from the
    /// light's angle; `None` for other worlds or when that light is gone.
    pub(crate) fn of(scene: &Scene) -> Option<Self> {
        let env = &scene.environment;
        if env.preset != EnvPreset::Sky || env.hdri_path.is_some() {
            return None;
        }
        let s = env.sky.as_ref()?.sun_dir;
        let dir = norm3([s[0] as f32, s[1] as f32, s[2] as f32]);
        let (light, angle) = scene.lights.iter().find_map(|l| match l.kind {
            LightKind::Sun { direction, angle_deg } => {
                let d = norm3([-direction[0] as f32, -direction[1] as f32, -direction[2] as f32]);
                (dot3(d, dir) > 0.99999).then_some((l, angle_deg))
            }
            _ => None,
        })?;
        let r = ((angle as f32).clamp(0.05, 10.0) * 0.5).to_radians();
        let omega = std::f32::consts::TAU * (1.0 - r.cos());
        let e = light.color.map(|c| c * light.energy.max(0.0));
        if e.iter().all(|&c| c <= 0.0) || dir[2] < -r.sin() {
            return None;
        }
        Some(Self {
            dir,
            cos_r: r.cos(),
            sin_r: r.sin(),
            centre: e.map(|c| c / (omega * (1.0 - LIMB_U / 3.0))),
        })
    }

    /// The disc's centre in pixels and a radius that covers it, when any of it can be in the frame.
    fn on_screen(&self, cam: &CameraRays, w: u32, h: u32) -> Option<(f32, f32, f32)> {
        let k = dot3(self.dir, cam.fwd);
        if k < 0.05 {
            return None;
        }
        let sx = dot3(self.dir, cam.right) / (k * cam.half_w);
        let sy = dot3(self.dir, cam.up) / (k * cam.half_h);
        let (px, py) = ((sx + 1.0) * 0.5 * w as f32, (1.0 - sy) * 0.5 * h as f32);
        let rad = self.sin_r / (k * k) / (2.0 * cam.half_w / w as f32) * 1.5 + 2.0;
        let inside = px + rad >= 0.0 && px - rad <= w as f32 && py + rad >= 0.0 && py - rad <= h as f32;
        inside.then_some((px, py, rad))
    }

    /// Radiance toward unit direction `d`, `None` outside the disc or below the horizon.
    fn radiance(&self, d: [f32; 3]) -> Option<[f32; 3]> {
        let c = dot3(d, self.dir);
        if c < self.cos_r || d[2] < 0.0 {
            return None;
        }
        let sin_t = (1.0 - c * c).max(0.0).sqrt();
        let mu = (1.0 - (sin_t / self.sin_r).powi(2)).max(0.0).sqrt();
        let limb = 1.0 - LIMB_U * (1.0 - mu);
        Some(self.centre.map(|v| v * limb))
    }
}

/// Is there anything for [`CameraPost`] to do: haze or ground fog, or a sky's sun disc in the frame?
pub(crate) fn wanted(scene: &Scene, cam: &CameraRays, w: u32, h: u32) -> bool {
    haze_wanted(&scene.environment) || SunDisc::of(scene).is_some_and(|s| s.on_screen(cam, w, h).is_some())
}

/// Haze / fog per pixel and the sun disc's additions, applied together after the denoiser.
pub(crate) struct CameraPost {
    haze: Option<HazeField>,
    disc: Vec<(usize, [f32; 3])>,
}

/// Inputs for reprojection after a camera edit. Retain even an off-screen
/// sun, without retaining the scene, light list or volume textures.
pub(crate) struct CameraAtmosphere {
    layers: Option<Layers>,
    sun: Option<SunDisc>,
}

impl CameraAtmosphere {
    pub(crate) fn of(scene: &Scene) -> Self {
        let env = &scene.environment;
        Self {
            layers: env.haze.as_ref().filter(|_| haze_wanted(env)).map(Layers::new),
            sun: SunDisc::of(scene),
        }
    }

    pub(crate) fn project(&self, map: &EnvMap, bvh: &Bvh, cam: &CameraRays, win: Window) -> Option<CameraPost> {
        let (w, h) = (win.film_w, win.film_h);
        let haze = self
            .layers
            .and_then(|layers| HazeField::compute(layers, map, bvh, cam, win));
        let mut disc = Vec::new();
        if let Some(sun) = self.sun {
            if let Some((cx, cy, rad)) = sun.on_screen(cam, w, h) {
                let (x0, x1) = (
                    (cx - rad).floor().max(win.x as f32) as u32,
                    ((cx + rad).ceil() as u32).min(win.x + win.w),
                );
                let (y0, y1) = (
                    (cy - rad).floor().max(win.y as f32) as u32,
                    ((cy + rad).ceil() as u32).min(win.y + win.h),
                );
                const N: u32 = 4;
                for py in y0..y1 {
                    for px in x0..x1 {
                        let mut acc = [0.0f32; 3];
                        for sy_i in 0..N {
                            for sx_i in 0..N {
                                let fx = px as f32 + (sx_i as f32 + 0.5) / N as f32;
                                let fy = py as f32 + (sy_i as f32 + 0.5) / N as f32;
                                let sx = (2.0 * fx / w as f32 - 1.0) * cam.half_w;
                                let sy = (1.0 - 2.0 * fy / h as f32) * cam.half_h;
                                let d = norm3(std::array::from_fn(|k| cam.fwd[k] + cam.right[k] * sx + cam.up[k] * sy));
                                let Some(l) = sun.radiance(d) else { continue };
                                if bvh.intersect(cam.eye, d, 1e-4, f32::INFINITY).is_some() {
                                    continue;
                                }
                                let t = self
                                    .layers
                                    .map_or(1.0, |f| f.to_sky(cam.eye[2] as f64, d[2] as f64) as f32);
                                for k in 0..3 {
                                    acc[k] += l[k] * t / (N * N) as f32;
                                }
                            }
                        }
                        if acc.iter().any(|&v| v > 0.0) {
                            disc.push((((py - win.y) * win.w + (px - win.x)) as usize, acc));
                        }
                    }
                }
            }
        }
        (haze.is_some() || !disc.is_empty()).then_some(CameraPost { haze, disc })
    }
}

impl CameraPost {
    /// For the pixels of `win` (the whole frame, or a region render's window of it).
    pub(crate) fn compute(scene: &Scene, map: &EnvMap, bvh: &Bvh, cam: &CameraRays, win: Window) -> Option<Self> {
        CameraAtmosphere::of(scene).project(map, bvh, cam, win)
    }

    /// Haze (`L * T + in-scatter`), then the sun disc, in place on the linear (pre tone mapping) image.
    pub(crate) fn apply(&self, img: &mut [[f32; 3]]) {
        if let Some(h) = &self.haze {
            h.apply(img);
        }
        for &(i, add) in &self.disc {
            for k in 0..3 {
                img[i][k] += add[k];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The closed forms agree with brute-force integration of `sigma0 * exp(-max(z, 0) / h)` along the segment.
    #[test]
    fn fog_optical_depth_closed_form() {
        let brute = |s0: f64, h: f64, z0: f64, z1: f64, dist: f64| {
            let n = 200_000;
            (0..n)
                .map(|i| {
                    let z = z0 + (z1 - z0) * (i as f64 + 0.5) / n as f64;
                    s0 * (-z.max(0.0) / h).exp() * dist / n as f64
                })
                .sum::<f64>()
        };
        for (z0, z1, dist) in [
            (1.7, 0.0, 500.0),
            (1.7, 140.0, 900.0),
            (30.0, 30.0, 2000.0),
            (-2.0, 5.0, 40.0),
            (5.0, 5.00001, 10.0),
        ] {
            for (s0, h) in [(KOSCHMIEDER / 20_000.0, 1200.0), (KOSCHMIEDER / 40.0, 4.0)] {
                let a = layer_depth(s0, h, z0, z1, dist);
                let b = brute(s0, h, z0, z1, dist);
                assert!(
                    (a - b).abs() <= 1e-6 * b.max(1e-9) + 1e-9,
                    "{z0}->{z1} over {dist}, h={h}: {a} vs {b}"
                );
            }
        }
        // Homogeneous limit: Koschmieder's visibility leaves 2 % at that distance.
        let t = (-layer_depth(KOSCHMIEDER / 10_000.0, 1e12, 0.0, 0.0, 10_000.0)).exp();
        assert!((t - 0.02).abs() < 1e-3, "{t}");
        // To the sky: the far end of a long climbing segment.
        let (s0, h, z0, dz) = (0.1, 4.0, 1.5, 0.2);
        let far = layer_depth(s0, h, z0, z0 + dz * 1e4, 1e4);
        assert!((layer_depth_to_sky(s0, h, z0, dz) - far).abs() < 1e-9);
        assert!(layer_depth_to_sky(s0, h, z0, 0.0).is_infinite() && layer_depth_to_sky(0.0, h, z0, 0.0) == 0.0);
    }

    fn scene_of(src: &str) -> neoblender_ir::Scene {
        let mut s = neoblender_dsl::SceneSession::new();
        s.eval_script(src, true).unwrap_or_else(|e| panic!("{e}"));
        s.scene
    }

    /// The baked world: the row-parallel bake equals the IR's one-thread bake bit for bit, and the sky's brightest
    /// texel sits next to the sun light's direction (the DSL fills the sky's sun from that light).
    #[test]
    fn sky_world_follows_the_sun_light() {
        let scene = scene_of(
            "light_sun(\"sun\", lat=-25.3444, lon=131.0369, date=\"2026-12-21\", time=\"18:40\", utc=9.5)\nenv(\"sky\")",
        );
        let env = &scene.environment;
        let (w, h) = (128, 64);
        let map = EnvMap::from_environment_sized(env, w, h);
        let serial = neoblender_ir::sky::SkyModel::new(env.sky.as_ref().unwrap()).bake_equirect(w, h);
        assert!(map
            .pixels
            .iter()
            .zip(&serial)
            .all(|(a, b)| a.map(f32::to_bits) == b.map(f32::to_bits)));
        let neoblender_ir::LightKind::Sun { direction, .. } = scene.lights[0].kind else {
            panic!()
        };
        let toward = direction.map(|v| -v as f32);
        let (mut best, mut at) = (0.0f32, [0.0f32; 3]);
        for j in 0..h {
            for i in 0..w {
                let p = map.pixels[j * w + i];
                if p[0] + p[1] + p[2] > best {
                    best = p[0] + p[1] + p[2];
                    let d = neoblender_ir::sky::equirect_dir(i, j, w, h);
                    at = [d[0] as f32, d[1] as f32, d[2] as f32];
                }
            }
        }
        // In clean air the brightest sky is the horizon glow under the sun: compare azimuths.
        let az = |v: [f32; 3]| v[1].atan2(v[0]).to_degrees();
        let daz = (az(at) - az(toward) + 540.0).rem_euclid(360.0) - 180.0;
        assert!(daz.abs() < 6.0, "brightest sky {at:?} vs sun {toward:?}");
        // And it is the direction the renderer's lookup uses: the map evaluated toward the sun beats the opposite.
        let back = [-toward[0], -toward[1], toward[2]];
        assert!(map.eval(toward)[0] > 5.0 * map.eval(back)[0]);
    }

    /// Haze end to end on a ground plane with a wall 4 km away: the far wall keeps about exp(-3.912 * 4000 / 2000)
    /// of its light, a near ground pixel nearly all, and the sky (no ground fog) all of it.
    #[test]
    fn haze_field_on_a_scene() {
        let scene = scene_of(
            "g = plane(20000, 20000)\nw = box(4000, 10, 400) | ground() | move(0, 4000, 0)\n\
             env(\"overcast\", visibility=2000)\ncam(\"c\", pos=(0, 0, 2), target=(0, 100, 2), lens=35)",
        );
        let ev = neoblender_kernel::evaluate_frame(&scene, 0.0);
        let (bvh, _, _) = Bvh::from_scene(&scene, &ev);
        let map = EnvMap::from_environment(&scene.environment);
        // Looking along +Y, level: the centre row hits the wall's base region, the top rows see the sky.
        let cam = CameraRays {
            eye: [0.0, 0.0, 2.0],
            fwd: [0.0, 1.0, 0.0],
            right: [1.0, 0.0, 0.0],
            up: [0.0, 0.0, 1.0],
            half_w: 0.2,
            half_h: 0.2,
        };
        let (w, h) = (16u32, 16u32);
        let layers = CameraAtmosphere::of(&scene).layers.unwrap();
        let f = HazeField::compute(layers, &map, &bvh, &cam, Window::full(w, h)).expect("haze applies");
        let at = |x: usize, y: usize| f.trans[y * w as usize + x];
        // Row 7: just above level, through to the wall (heights ~2..35 m, so the haze is almost homogeneous).
        let wall = at(8, 7);
        assert!((wall - (-3.912f32 * 2.0).exp()).abs() < 0.01, "wall {wall}");
        assert_eq!(at(8, 0), 1.0, "sky keeps its light");
        let ground = at(8, 15);
        assert!(ground > 0.9 && ground < 1.0, "near ground {ground}");
        // Applying: the wall pixel moves to the horizon colour, the sky pixel is untouched.
        let mut img = vec![[0.0f32; 3]; (w * h) as usize];
        img[0] = [0.7, 0.8, 0.9];
        f.apply(&mut img);
        assert_eq!(img[0], [0.7, 0.8, 0.9]);
        let horizon = horizon_at(&horizon_colours(&map), [0.0, 1.0, 0.0]);
        let px = img[7 * w as usize + 8];
        assert!(
            (px[1] - horizon[1] * (1.0 - wall)).abs() < 0.02 * horizon[1],
            "{px:?} vs {horizon:?}"
        );
        // A small scene is left alone (nothing far enough to change a pixel).
        let small =
            scene_of("b = box(1,1,1)\nenv(\"overcast\", visibility=20000)\ncam(\"c\", pos=(3,-3,2), target=(0,0,0.5))");
        let ev = neoblender_kernel::evaluate_frame(&small, 0.0);
        let (bvh, _, _) = Bvh::from_scene(&small, &ev);
        let layers = CameraAtmosphere::of(&small).layers.unwrap();
        assert!(HazeField::compute(layers, &map, &bvh, &cam, Window::full(w, h)).is_none());
    }

    /// Through the still renderer (CPU): with haze the far wall brightens toward the overcast horizon, the sky does
    /// not change, and without `visibility=` the image is unchanged by this module.
    #[test]
    fn still_render_applies_haze_before_tone_mapping() {
        let src = |extra: &str| {
            format!(
                "g = plane(20000, 20000) | material(\"matte_black\")\nw = box(4000, 10, 400) | ground() | move(0, 4000, 0) \
                 | material(\"matte_black\")\nenv(\"overcast\"{extra})\ncam(\"c\", pos=(0, 0, 2), target=(0, 100, 10), lens=35)"
            )
        };
        let opts = crate::PathTraceOptions {
            width: 24,
            height: 16,
            samples: 4,
            denoise: false,
            device: crate::RenderDevice::Cpu,
            ..Default::default()
        };
        let render = |s: &str| {
            let scene = scene_of(s);
            let ev = neoblender_kernel::evaluate_frame(&scene, 0.0);
            crate::render_pathtrace(&scene, &ev, &opts)
        };
        let clear = render(&src(""));
        let hazy = render(&src(", visibility=2000"));
        let px = |img: &crate::ImageBuffer, x: usize, y: usize| {
            let i = (y * 24 + x) * 4;
            img.rgba[i] as i32 + img.rgba[i + 1] as i32 + img.rgba[i + 2] as i32
        };
        // Row 9 sees the far wall about a degree up (black in the clear render), row 0 the sky.
        let (y_wall, y_sky) = (9, 0);
        assert!(
            px(&hazy, 12, y_wall) > px(&clear, 12, y_wall) + 60,
            "{} vs {}",
            px(&hazy, 12, y_wall),
            px(&clear, 12, y_wall)
        );
        assert_eq!(px(&hazy, 12, y_sky), px(&clear, 12, y_sky));
    }

    /// The sky's sun disc for camera rays: it integrates back to the sun light's irradiance, hides behind geometry,
    /// and is not in the world map that lights the scene (nothing is lit twice).
    #[test]
    fn sun_disc_is_for_camera_rays_only() {
        let post = |extra: &str| {
            let scene = scene_of(&format!(
                "light_sun(\"sun\", dir=(0, -1, -0.2), energy=2, angle=2)\nenv(\"sky\")\n{extra}\
                 cam(\"c\", pos=(0, 0, 1), target=(0, 10, 3), lens=50)"
            ));
            let ev = neoblender_kernel::evaluate_frame(&scene, 0.0);
            let (bvh, _, _) = Bvh::from_scene(&scene, &ev);
            let map = EnvMap::from_environment_sized(&scene.environment, 64, 32);
            let f = [0.0f32, 10.0, 2.0];
            let l = (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt();
            let fwd = f.map(|v| v / l);
            let right = norm3([fwd[1], -fwd[0], 0.0]);
            let up = [
                right[1] * fwd[2] - right[2] * fwd[1],
                right[2] * fwd[0] - right[0] * fwd[2],
                right[0] * fwd[1] - right[1] * fwd[0],
            ];
            let cam = CameraRays {
                eye: [0.0, 0.0, 1.0],
                fwd,
                right,
                up,
                half_w: 0.36,
                half_h: 0.36 * 180.0 / 320.0,
            };
            let disc = SunDisc::of(&scene).expect("sky sun");
            (
                CameraPost::compute(&scene, &map, &bvh, &cam, Window::full(320, 180)),
                disc,
                map,
                wanted(&scene, &cam, 320, 180),
            )
        };
        let (p, disc, map, want) = post("");
        let p = p.expect("the sun is in the frame");
        assert!(want && p.haze.is_none());
        // Sum of the disc over pixel solid angles (pixels near the image centre) = the light's irradiance.
        let pix = (2.0 * 0.36 / 320.0) * (2.0 * 0.36 * 180.0 / 320.0 / 180.0);
        let e: [f32; 3] = std::array::from_fn(|k| p.disc.iter().map(|(_, a)| a[k]).sum::<f32>() * pix);
        assert!(
            (e[0] - 2.0).abs() < 0.06 && (e[2] - 1.8).abs() < 0.06,
            "disc integrates to {e:?}"
        );
        // The world map toward the sun holds only the sky's glow, thousands of times dimmer than the disc.
        assert!(map.eval(disc.dir)[0] * 100.0 < disc.centre[0]);
        // A wall in front hides it; looking away, there is nothing to add.
        let (hidden, _, _, _) = post("w = box(40, 1, 40) | ground() | move(0, 30, 0)\n");
        assert!(hidden.is_none_or(|p| p.disc.is_empty()));
        let away = scene_of(
            "light_sun(\"sun\", dir=(0, -1, -0.2))\nenv(\"sky\")\ncam(\"c\", pos=(0, 0, 1), target=(0, -10, 1))",
        );
        let cam = CameraRays {
            eye: [0.0, 0.0, 1.0],
            fwd: [0.0, -1.0, 0.0],
            right: [-1.0, 0.0, 0.0],
            up: [0.0, 0.0, 1.0],
            half_w: 0.36,
            half_h: 0.2,
        };
        assert!(SunDisc::of(&away).unwrap().on_screen(&cam, 320, 180).is_none());
    }

    #[test]
    fn haze_fades_far_surfaces_toward_the_horizon() {
        let layers = Layers::new(&Haze {
            visibility: 10_000.0,
            height: 1200.0,
            fog_visibility: 0.0,
            fog_height: 4.0,
        });
        let near = layers.to_surface(1.7, 0.0, 50.0);
        let far = layers.to_surface(1.7, 0.0, 10_000.0);
        assert!(near > 0.98 && far < 0.03 && far > 0.01, "{near} {far}");
        // A mountain top 1 km up, 10 km away, is clearer than flat ground at the same distance.
        assert!(layers.to_surface(1.7, 1000.0, 10_000.0) > far);
        // Haze alone never veils the sky; ground fog does, most at the horizon.
        assert_eq!(layers.to_sky(1.7, 0.05), 1.0);
        let fog = Layers::new(&Haze {
            visibility: 0.0,
            height: 1200.0,
            fog_visibility: 40.0,
            fog_height: 4.0,
        });
        assert!(fog.to_sky(1.7, 0.02) < fog.to_sky(1.7, 0.5) && fog.to_sky(1.7, 1.0) > 0.5);
    }
}
