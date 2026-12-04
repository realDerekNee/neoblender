use crate::bvh::{resolve_camera, Bvh};
use crate::denoiser::{denoise_atrous, DenoiseBuffers};
use crate::image::{hdr_to_rgba8, ImageBuffer};
use crate::procedural::{eval_environment, eval_material_albedo, eval_material_roughness};
use hb_ir::{EvaluatedFrame, Light, LightKind, Material, Scene, Vec3};
use rayon::prelude::*;
use std::f32::consts::{PI, TAU};

#[derive(Debug, Clone)]
pub struct PathTraceOptions {
    pub width: u32,
    pub height: u32,
    pub samples: u32,
    pub max_bounces: u32,
    pub denoise: bool,
    pub seed: u64,
}

impl Default for PathTraceOptions {
    fn default() -> Self {
        Self {
            width: 512,
            height: 512,
            samples: 32,
            max_bounces: 6,
            denoise: true,
            seed: 42,
        }
    }
}

/// Fast, deterministic per-pixel PRNG (SplitMix64 + xorshift).
#[derive(Clone, Copy)]
struct Rng {
    state: u64,
}

impl Rng {
    #[inline]
    fn new(seed: u64) -> Self {
        let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        s = (s ^ (s >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        s = (s ^ (s >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        Self {
            state: (s ^ (s >> 31)) | 1,
        }
    }

    #[inline]
    fn next_u32(&mut self) -> u32 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        ((x.wrapping_mul(0x2545_F491_4F6C_DD1D)) >> 32) as u32
    }

    #[inline]
    fn next_f32(&mut self) -> f32 {
        // Uniform in [0, 1)
        (self.next_u32() >> 8) as f32 * (1.0 / 16_777_216.0)
    }
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn norm3(a: [f32; 3]) -> [f32; 3] {
    let l = dot3(a, a).sqrt();
    if l > 1e-8 {
        [a[0] / l, a[1] / l, a[2] / l]
    } else {
        [0.0, 0.0, 1.0]
    }
}

#[inline]
fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn mul3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] * b[0], a[1] * b[1], a[2] * b[2]]
}

#[inline]
fn scale3(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn neg3(a: [f32; 3]) -> [f32; 3] {
    [-a[0], -a[1], -a[2]]
}

#[inline]
fn reflect3(i: [f32; 3], n: [f32; 3]) -> [f32; 3] {
    sub3(i, scale3(n, 2.0 * dot3(i, n)))
}

#[inline]
fn clamp_firefly(c: [f32; 3], max_lum: f32) -> [f32; 3] {
    let lum = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
    if !lum.is_finite() || lum <= 0.0 {
        return [0.0, 0.0, 0.0];
    }
    if lum > max_lum {
        let s = max_lum / lum;
        [c[0] * s, c[1] * s, c[2] * s]
    } else {
        c
    }
}

/// Branchless Pixar ONB (Duff et al. 2017).
#[derive(Clone, Copy)]
struct Onb {
    t: [f32; 3],
    b: [f32; 3],
    n: [f32; 3],
}

impl Onb {
    #[inline]
    fn from_normal(n: [f32; 3]) -> Self {
        let sign = if n[2] >= 0.0 { 1.0f32 } else { -1.0f32 };
        let a = -1.0 / (sign + n[2]);
        let b_val = n[0] * n[1] * a;
        let t = [1.0 + sign * n[0] * n[0] * a, sign * b_val, -sign * n[0]];
        let b = [b_val, sign + n[1] * n[1] * a, -n[1]];
        Self { t, b, n }
    }

    #[inline]
    fn to_local(&self, v: [f32; 3]) -> [f32; 3] {
        [dot3(v, self.t), dot3(v, self.b), dot3(v, self.n)]
    }

    #[inline]
    fn to_world(&self, v: [f32; 3]) -> [f32; 3] {
        [
            self.t[0] * v[0] + self.b[0] * v[1] + self.n[0] * v[2],
            self.t[1] * v[0] + self.b[1] * v[1] + self.n[1] * v[2],
            self.t[2] * v[0] + self.b[2] * v[1] + self.n[2] * v[2],
        ]
    }
}

/// Concentric disk mapping (Shirley & Chiu).
#[inline]
fn sample_disk(u1: f32, u2: f32) -> (f32, f32) {
    let a = 2.0 * u1 - 1.0;
    let b = 2.0 * u2 - 1.0;
    if a == 0.0 && b == 0.0 {
        return (0.0, 0.0);
    }
    let (r, phi) = if a.abs() > b.abs() {
        (a, (PI * 0.25) * (b / a))
    } else {
        (b, (PI * 0.5) - (PI * 0.25) * (a / b))
    };
    (r * phi.cos(), r * phi.sin())
}

#[inline]
fn sample_cosine_hemisphere(u1: f32, u2: f32) -> [f32; 3] {
    let r = u1.sqrt();
    let phi = TAU * u2;
    let x = r * phi.cos();
    let y = r * phi.sin();
    let z = (1.0 - u1).max(0.0).sqrt();
    [x, y, z]
}

#[inline]
fn ggx_d(ndoth: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    let d = ndoth * ndoth * (a2 - 1.0) + 1.0;
    a2 / (PI * d * d).max(1e-12)
}

#[inline]
fn ggx_lambda(cos_theta: f32, alpha: f32) -> f32 {
    let cos2 = (cos_theta * cos_theta).max(1e-6);
    let tan2 = (1.0 - cos2).max(0.0) / cos2;
    0.5 * ((1.0 + alpha * alpha * tan2).sqrt() - 1.0)
}

#[inline]
fn ggx_g1(cos_theta: f32, alpha: f32) -> f32 {
    if cos_theta <= 0.0 {
        return 0.0;
    }
    1.0 / (1.0 + ggx_lambda(cos_theta, alpha))
}

#[inline]
fn ggx_g2(ndotv: f32, ndotl: f32, alpha: f32) -> f32 {
    if ndotv <= 0.0 || ndotl <= 0.0 {
        return 0.0;
    }
    1.0 / (1.0 + ggx_lambda(ndotv, alpha) + ggx_lambda(ndotl, alpha))
}

#[inline]
fn fresnel_schlick(cos_theta: f32, f0: [f32; 3]) -> [f32; 3] {
    let t = (1.0 - cos_theta.clamp(0.0, 1.0)).powi(5);
    [
        f0[0] + (1.0 - f0[0]) * t,
        f0[1] + (1.0 - f0[1]) * t,
        f0[2] + (1.0 - f0[2]) * t,
    ]
}

/// Exact unpolarized dielectric Fresnel reflectance for `eta = n_i / n_t`.
#[inline]
fn fresnel_dielectric(cos_i: f32, eta: f32) -> f32 {
    let cos_i = cos_i.clamp(0.0, 1.0);
    let sin2_t = eta * eta * (1.0 - cos_i * cos_i);
    if sin2_t >= 1.0 {
        return 1.0; // Total internal reflection
    }
    let cos_t = (1.0 - sin2_t).max(0.0).sqrt();
    let rs = (eta * cos_i - cos_t) / (eta * cos_i + cos_t).max(1e-8);
    let rp = (cos_i - eta * cos_t) / (cos_i + eta * cos_t).max(1e-8);
    (0.5 * (rs * rs + rp * rp)).clamp(0.0, 1.0)
}

/// Heitz (2018) GGX Visible Normal Distribution Function (VNDF) importance sampling in local tangent space.
#[inline]
fn sample_ggx_vndf(ve: [f32; 3], alpha: f32, u1: f32, u2: f32) -> [f32; 3] {
    let vh = norm3([alpha * ve[0], alpha * ve[1], ve[2].max(1e-4)]);
    let lensq = vh[0] * vh[0] + vh[1] * vh[1];
    let t1 = if lensq > 1e-12 {
        let inv = 1.0 / lensq.sqrt();
        [-vh[1] * inv, vh[0] * inv, 0.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let t2 = cross3(vh, t1);

    let r = u1.sqrt();
    let phi = TAU * u2;
    let t1_s = r * phi.cos();
    let mut t2_s = r * phi.sin();
    let s = 0.5 * (1.0 + vh[2]);
    t2_s = (1.0 - s) * (1.0 - t1_s * t1_s).max(0.0).sqrt() + s * t2_s;

    let nz = (1.0 - t1_s * t1_s - t2_s * t2_s).max(0.0).sqrt();
    let nh = [
        t1[0] * t1_s + t2[0] * t2_s + vh[0] * nz,
        t1[1] * t1_s + t2[1] * t2_s + vh[1] * nz,
        t1[2] * t1_s + t2[2] * t2_s + vh[2] * nz,
    ];
    norm3([alpha * nh[0], alpha * nh[1], nh[2].max(1e-5)])
}

/// Evaluate Principled Cook-Torrance BSDF (diffuse + GGX specular + clearcoat) and mixture PDF.
#[inline]
fn eval_principled_bsdf(
    wo_l: [f32; 3],
    wi_l: [f32; 3],
    albedo: [f32; 3],
    metallic: f32,
    alpha: f32,
    f0_dielectric: f32,
    clearcoat: f32,
    cc_alpha: f32,
    w_diff: f32,
    w_spec: f32,
    w_cc: f32,
) -> ([f32; 3], f32) {
    let ndotv = wo_l[2];
    let ndotl = wi_l[2];
    if ndotv <= 1e-5 || ndotl <= 1e-5 {
        return ([0.0; 3], 0.0);
    }
    let h = norm3(add3(wo_l, wi_l));
    let ndoth = h[2].max(1e-6);
    let vdoth = dot3(wo_l, h).max(1e-6);

    let f0 = [
        f0_dielectric + (albedo[0] - f0_dielectric) * metallic,
        f0_dielectric + (albedo[1] - f0_dielectric) * metallic,
        f0_dielectric + (albedo[2] - f0_dielectric) * metallic,
    ];
    let f = fresnel_schlick(vdoth, f0);
    let d = ggx_d(ndoth, alpha);
    let g2 = ggx_g2(ndotv, ndotl, alpha);
    let spec_denom = (4.0 * ndotv * ndotl).max(1e-6);
    let spec_factor = (d * g2) / spec_denom;

    let diff_scale = (1.0 - metallic) / PI;
    let mut brdf = [
        albedo[0] * diff_scale * (1.0 - f[0]) + f[0] * spec_factor,
        albedo[1] * diff_scale * (1.0 - f[1]) + f[1] * spec_factor,
        albedo[2] * diff_scale * (1.0 - f[2]) + f[2] * spec_factor,
    ];

    let pdf_diff = ndotl / PI;
    let pdf_spec = (ggx_g1(ndotv, alpha) * d) / (4.0 * ndotv).max(1e-6);
    let mut pdf_cc = 0.0f32;

    if clearcoat > 1e-4 {
        let f_cc = fresnel_schlick(vdoth, [0.04, 0.04, 0.04])[0];
        let d_cc = ggx_d(ndoth, cc_alpha);
        let g_cc = ggx_g2(ndotv, ndotl, cc_alpha);
        let cc_val = 0.25 * clearcoat * (d_cc * g_cc * f_cc) / spec_denom;
        let atten = 1.0 - 0.25 * clearcoat * f_cc;
        brdf[0] = brdf[0] * atten + cc_val;
        brdf[1] = brdf[1] * atten + cc_val;
        brdf[2] = brdf[2] * atten + cc_val;
        pdf_cc = (ggx_g1(ndotv, cc_alpha) * d_cc) / (4.0 * ndotv).max(1e-6);
    }

    let pdf = w_diff * pdf_diff + w_spec * pdf_spec + w_cc * pdf_cc;
    (brdf, pdf)
}

#[inline]
fn lobe_weights(metallic: f32, clearcoat: f32) -> (f32, f32, f32) {
    let diff = (1.0 - metallic).max(0.05);
    let spec = 0.35 + 0.65 * metallic;
    let cc = clearcoat * 0.25;
    let sum = diff + spec + cc;
    (diff / sum, spec / sum, cc / sum)
}

struct PreparedLight {
    kind: PreparedLightKind,
    radiance_rgb: [f32; 3],
}

enum PreparedLightKind {
    Sun {
        to_sun: [f32; 3],
        onb: Onb,
        tan_half_angle: f32,
    },
    Area {
        pos: [f32; 3],
        normal: [f32; 3],
        u_axis: [f32; 3],
        v_axis: [f32; 3],
        size_u: f32,
        size_v: f32,
    },
    Point {
        pos: [f32; 3],
        radius: f32,
    },
    Spot {
        pos: [f32; 3],
        axis: [f32; 3],
        outer_cos: f32,
        inner_cos: f32,
    },
}

fn prepare_lights(lights: &[Light]) -> Vec<PreparedLight> {
    let mut out = Vec::with_capacity(lights.len());
    for l in lights {
        if l.energy <= 0.0 {
            continue;
        }
        let rad = [
            l.color[0] * l.energy,
            l.color[1] * l.energy,
            l.color[2] * l.energy,
        ];
        match l.kind {
            LightKind::Sun {
                direction,
                angle_deg,
            } => {
                let d = Vec3::from_array(direction).normalized();
                let to_sun = [-d.x as f32, -d.y as f32, -d.z as f32];
                let to_sun = norm3(to_sun);
                let half_rad = (angle_deg.clamp(0.0, 20.0) * 0.5).to_radians() as f32;
                out.push(PreparedLight {
                    kind: PreparedLightKind::Sun {
                        to_sun,
                        onb: Onb::from_normal(to_sun),
                        tan_half_angle: half_rad.tan(),
                    },
                    radiance_rgb: rad,
                });
            }
            LightKind::Area {
                position,
                target,
                size,
            } => {
                let p = [position[0] as f32, position[1] as f32, position[2] as f32];
                let t = [target[0] as f32, target[1] as f32, target[2] as f32];
                let normal = norm3(sub3(t, p));
                let onb = Onb::from_normal(normal);
                out.push(PreparedLight {
                    kind: PreparedLightKind::Area {
                        pos: p,
                        normal,
                        u_axis: onb.t,
                        v_axis: onb.b,
                        size_u: (size[0] as f32).max(0.01),
                        size_v: (size[1] as f32).max(0.01),
                    },
                    radiance_rgb: rad,
                });
            }
            LightKind::Point { position, radius } => {
                out.push(PreparedLight {
                    kind: PreparedLightKind::Point {
                        pos: [position[0] as f32, position[1] as f32, position[2] as f32],
                        radius: (radius as f32).max(0.0),
                    },
                    radiance_rgb: rad,
                });
            }
            LightKind::Spot {
                position,
                target,
                spot_deg,
                blend,
            } => {
                let p = [position[0] as f32, position[1] as f32, position[2] as f32];
                let t = [target[0] as f32, target[1] as f32, target[2] as f32];
                let axis = norm3(sub3(t, p));
                let half_deg = spot_deg.clamp(1.0, 178.0) * 0.5;
                let outer_cos = (half_deg.to_radians() as f32).cos();
                let inner_deg = half_deg * (1.0 - blend.clamp(0.0, 0.99));
                let inner_cos = (inner_deg.to_radians() as f32).cos().max(outer_cos + 1e-4);
                out.push(PreparedLight {
                    kind: PreparedLightKind::Spot {
                        pos: p,
                        axis,
                        outer_cos,
                        inner_cos,
                    },
                    radiance_rgb: rad,
                });
            }
        }
    }
    out
}

/// Evaluate direct illumination (Next Event Estimation) from all analytical scene lights.
#[allow(clippy::too_many_arguments)]
fn eval_direct_lights(
    lights: &[PreparedLight],
    bvh: &Bvh,
    materials: &[Material],
    hit_pos: [f32; 3],
    geo_n: [f32; 3],
    onb: &Onb,
    wo_l: [f32; 3],
    albedo: [f32; 3],
    metallic: f32,
    alpha: f32,
    f0_dielectric: f32,
    clearcoat: f32,
    cc_alpha: f32,
    w_diff: f32,
    w_spec: f32,
    w_cc: f32,
    rng: &mut Rng,
) -> [f32; 3] {
    if lights.is_empty() {
        return [0.0, 0.0, 0.0];
    }
    let shadow_origin = add3(hit_pos, scale3(geo_n, 2.5e-4));
    let mut accum = [0.0f32; 3];

    for light in lights {
        let (wi, max_dist, li) = match &light.kind {
            PreparedLightKind::Sun {
                to_sun,
                onb: sun_onb,
                tan_half_angle,
            } => {
                let dir = if *tan_half_angle > 1e-5 {
                    let (dx, dy) = sample_disk(rng.next_f32(), rng.next_f32());
                    norm3(sun_onb.to_world([dx * tan_half_angle, dy * tan_half_angle, 1.0]))
                } else {
                    *to_sun
                };
                (dir, 1e6f32, light.radiance_rgb)
            }
            PreparedLightKind::Area {
                pos,
                normal,
                u_axis,
                v_axis,
                size_u,
                size_v,
            } => {
                let ru = (rng.next_f32() - 0.5) * size_u;
                let rv = (rng.next_f32() - 0.5) * size_v;
                let sample_p = add3(add3(*pos, scale3(*u_axis, ru)), scale3(*v_axis, rv));
                let to_l = sub3(sample_p, shadow_origin);
                let dist2 = dot3(to_l, to_l);
                if dist2 < 1e-8 {
                    continue;
                }
                let dist = dist2.sqrt();
                let dir = scale3(to_l, 1.0 / dist);
                let cos_l = dot3(neg3(dir), *normal);
                if cos_l <= 0.0 {
                    continue;
                }
                let atten = cos_l / (PI * dist2.max(0.05));
                (dir, dist - 2e-4, scale3(light.radiance_rgb, atten))
            }
            PreparedLightKind::Point { pos, radius } => {
                let sample_p = if *radius > 1e-4 {
                    let z = 1.0 - 2.0 * rng.next_f32();
                    let r = (1.0 - z * z).max(0.0).sqrt();
                    let phi = TAU * rng.next_f32();
                    add3(*pos, [r * phi.cos() * radius, r * phi.sin() * radius, z * radius])
                } else {
                    *pos
                };
                let to_l = sub3(sample_p, shadow_origin);
                let dist2 = dot3(to_l, to_l);
                if dist2 < 1e-8 {
                    continue;
                }
                let dist = dist2.sqrt();
                let dir = scale3(to_l, 1.0 / dist);
                let atten = 1.0 / (4.0 * PI * dist2.max(0.05));
                (dir, dist - 2e-4, scale3(light.radiance_rgb, atten))
            }
            PreparedLightKind::Spot {
                pos,
                axis,
                outer_cos,
                inner_cos,
            } => {
                let to_l = sub3(*pos, shadow_origin);
                let dist2 = dot3(to_l, to_l);
                if dist2 < 1e-8 {
                    continue;
                }
                let dist = dist2.sqrt();
                let dir = scale3(to_l, 1.0 / dist);
                let cos_a = dot3(neg3(dir), *axis);
                if cos_a <= *outer_cos {
                    continue;
                }
                let t = ((cos_a - outer_cos) / (inner_cos - outer_cos)).clamp(0.0, 1.0);
                let falloff = t * t * (3.0 - 2.0 * t);
                let atten = falloff / (4.0 * PI * dist2.max(0.05));
                (dir, dist - 2e-4, scale3(light.radiance_rgb, atten))
            }
        };

        let wi_l = onb.to_local(wi);
        let ndotl = wi_l[2];
        if ndotl <= 1e-5 || dot3(wi, geo_n) <= 0.0 {
            continue;
        }

        let trans = bvh.transmittance(shadow_origin, wi, 1e-4, max_dist.max(1e-4), materials);
        if trans[0] <= 0.0 && trans[1] <= 0.0 && trans[2] <= 0.0 {
            continue;
        }

        let (brdf, _) = eval_principled_bsdf(
            wo_l,
            wi_l,
            albedo,
            metallic,
            alpha,
            f0_dielectric,
            clearcoat,
            cc_alpha,
            w_diff,
            w_spec,
            w_cc,
        );
        let contrib = mul3(mul3(brdf, li), trans);
        accum[0] += contrib[0] * ndotl;
        accum[1] += contrib[1] * ndotl;
        accum[2] += contrib[2] * ndotl;
    }

    accum
}

/// Multi-threaded Physically-Based Monte Carlo Path Tracer with SAH-BVH, GGX VNDF,
/// Clearcoat, Dielectric Glass Transmission, Next Event Estimation, Thin-Lens DoF, and A-Trous Denoising.
pub fn render_pathtrace(scene: &Scene, frame: &EvaluatedFrame, opts: &PathTraceOptions) -> ImageBuffer {
    let w = opts.width.max(1);
    let h = opts.height.max(1);
    let samples = opts.samples.max(1);
    let max_bounces = opts.max_bounces.max(1);
    let aspect = w as f64 / h as f64;

    let (bvh, materials, _) = Bvh::from_scene(scene, frame);
    let lights = prepare_lights(&scene.lights);

    let (eye, target, up, cam) = resolve_camera(scene, frame, aspect, None);
    let forward = (target - eye).normalized();
    let up_ref = if forward.dot(up).abs() > 0.999 {
        Vec3::Y
    } else {
        up
    };
    let right = forward.cross(up_ref).normalized();
    let cam_up = right.cross(forward).normalized();

    let fov_y = cam.fov_y_rad(aspect).clamp(0.15, 2.5);
    let half_h = (fov_y * 0.5).tan() as f32;
    let half_w = half_h * (aspect as f32);

    let eye_f = [eye.x as f32, eye.y as f32, eye.z as f32];
    let fwd_f = [forward.x as f32, forward.y as f32, forward.z as f32];
    let right_f = [right.x as f32, right.y as f32, right.z as f32];
    let up_f = [cam_up.x as f32, cam_up.y as f32, cam_up.z as f32];

    let (aperture_radius, focus_dist) = match cam.dof_fstop {
        Some(fstop) if fstop > 0.0 => {
            let focal_m = (cam.lens_mm * 0.001).max(0.01) as f32;
            let fd = cam
                .dof_focus_dist
                .unwrap_or_else(|| (target - eye).length())
                .max(0.05) as f32;
            (0.5 * focal_m / (fstop as f32).max(0.5), fd)
        }
        _ => (0.0f32, 1.0f32),
    };

    let pixel_count = (w as usize) * (h as usize);
    let mut color_buf = vec![[0.0f32; 3]; pixel_count];
    let mut albedo_buf = vec![[0.0f32; 3]; pixel_count];
    let mut normal_buf = vec![[0.0f32; 3]; pixel_count];
    let mut depth_buf = vec![0.0f32; pixel_count];

    let inv_w = 1.0 / w as f32;
    let inv_h = 1.0 / h as f32;
    let inv_spp = 1.0 / samples as f32;
    let env = &scene.environment;
    let base_seed = opts.seed;

    let wu = w as usize;
    // Zero-allocation parallel scanline tracing with per-pixel AOV capture
    color_buf
        .par_chunks_mut(wu)
        .zip(albedo_buf.par_chunks_mut(wu))
        .zip(normal_buf.par_chunks_mut(wu))
        .zip(depth_buf.par_chunks_mut(wu))
        .enumerate()
        .for_each(|(py_u, (((row_col, row_alb), row_nrm), row_dep))| {
            let py = py_u as u32;

            for px in 0..w {
                let mut rng = Rng::new(
                    base_seed
                        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                        ^ ((py as u64) << 32)
                        ^ ((px as u64).wrapping_mul(0x517C_C1B7_2722_0A95)),
                );

                let mut sum_rad = [0.0f32; 3];
                let mut sum_alb = [0.0f32; 3];
                let mut sum_nrm = [0.0f32; 3];
                let mut sum_dep = 0.0f32;
                let mut hit_count = 0u32;

                // Stratified jitter grid when samples >= 4
                let grid_n = (samples as f32).sqrt().floor().max(1.0) as u32;
                let inv_grid = 1.0 / grid_n as f32;

                for s in 0..samples {
                    let (jx, jy) = if s < grid_n * grid_n {
                        let gx = (s % grid_n) as f32;
                        let gy = (s / grid_n) as f32;
                        (
                            (gx + rng.next_f32()) * inv_grid,
                            (gy + rng.next_f32()) * inv_grid,
                        )
                    } else {
                        (rng.next_f32(), rng.next_f32())
                    };

                    let ndc_x = (2.0 * ((px as f32 + jx) * inv_w) - 1.0) * half_w;
                    let ndc_y = (1.0 - 2.0 * ((py as f32 + jy) * inv_h)) * half_h;

                    let pinhole_dir = norm3(add3(
                        add3(fwd_f, scale3(right_f, ndc_x)),
                        scale3(up_f, ndc_y),
                    ));

                    let (mut ray_o, mut ray_d) = if aperture_radius > 1e-6 {
                        let (dx, dy) = sample_disk(rng.next_f32(), rng.next_f32());
                        let lens_off = add3(
                            scale3(right_f, dx * aperture_radius),
                            scale3(up_f, dy * aperture_radius),
                        );
                        let focus_pt = add3(eye_f, scale3(pinhole_dir, focus_dist));
                        let ro = add3(eye_f, lens_off);
                        (ro, norm3(sub3(focus_pt, ro)))
                    } else {
                        (eye_f, pinhole_dir)
                    };

                    let mut throughput = [1.0f32; 3];
                    let mut radiance = [0.0f32; 3];

                    for bounce in 0..=max_bounces {
                        let Some(hit) = bvh.intersect(ray_o, ray_d, 1e-4, 1e6) else {
                            let sky = eval_environment(
                                env,
                                Vec3::new(ray_d[0] as f64, ray_d[1] as f64, ray_d[2] as f64),
                            );
                            let sky_c = if bounce > 0 {
                                clamp_firefly(sky, 16.0)
                            } else {
                                sky
                            };
                            radiance = add3(radiance, mul3(throughput, sky_c));
                            if bounce == 0 {
                                sum_alb = add3(sum_alb, sky);
                            }
                            break;
                        };

                        let tri = &bvh.tris[hit.tri_idx as usize];
                        let mat = &materials[tri.mat_idx as usize];

                        let hit_pos = add3(ray_o, scale3(ray_d, hit.t));
                        let wo = neg3(ray_d);
                        let front_face = dot3(tri.geo_n, wo) >= 0.0;
                        let geo_n = if front_face {
                            tri.geo_n
                        } else {
                            neg3(tri.geo_n)
                        };

                        let mut sh_n = tri.interpolate_normal(hit.u, hit.v);
                        if dot3(sh_n, wo) < 0.0 {
                            sh_n = neg3(sh_n);
                        }
                        // Prevent shading normal from pointing into geometry relative to geometric normal
                        if dot3(sh_n, geo_n) < 0.05 {
                            sh_n = geo_n;
                        }

                        let uv = tri.interpolate_uv(hit.u, hit.v);
                        let wp_v3 =
                            Vec3::new(hit_pos[0] as f64, hit_pos[1] as f64, hit_pos[2] as f64);
                        let albedo = eval_material_albedo(mat, wp_v3, uv);

                        // Stochastic alpha pass-through for non-transmissive alpha cutouts
                        if mat.alpha < 0.999
                            && mat.transmission < 0.01
                            && rng.next_f32() > mat.alpha.clamp(0.0, 1.0)
                        {
                            ray_o = add3(hit_pos, scale3(ray_d, 3e-4));
                            continue;
                        }

                        // Record primary AOVs for edge-aware denoising
                        if bounce == 0 {
                            let aov_a = if mat.emission_strength > 0.01 {
                                add3(albedo, scale3(mat.emission, mat.emission_strength.min(2.0)))
                            } else {
                                albedo
                            };
                            sum_alb = add3(sum_alb, aov_a);
                            sum_nrm = add3(sum_nrm, sh_n);
                            sum_dep += hit.t;
                            hit_count += 1;
                        }

                        // Material emission
                        if mat.emission_strength > 0.0 {
                            let em = scale3(mat.emission, mat.emission_strength);
                            let em_c = if bounce > 0 {
                                clamp_firefly(em, 14.0)
                            } else {
                                em
                            };
                            radiance = add3(radiance, mul3(throughput, em_c));
                        }

                        if bounce == max_bounces {
                            break;
                        }

                        let rough = eval_material_roughness(mat, wp_v3, uv);
                        let alpha = (rough * rough).max(0.001);
                        let metallic = mat.metallic.clamp(0.0, 1.0);
                        let ior = mat.ior.clamp(1.01, 3.0);
                        let trans_prob = (mat.transmission * (1.0 - metallic)).clamp(0.0, 1.0);

                        let onb = Onb::from_normal(sh_n);
                        let wo_l = onb.to_local(wo);

                        // Dielectric Glass / Transmission branch
                        if trans_prob > 0.01 && rng.next_f32() < trans_prob {
                            let eta = if front_face { 1.0 / ior } else { ior };
                            let h_l = if rough < 0.035 {
                                [0.0, 0.0, 1.0]
                            } else {
                                sample_ggx_vndf(
                                    [wo_l[0], wo_l[1], wo_l[2].max(1e-4)],
                                    alpha,
                                    rng.next_f32(),
                                    rng.next_f32(),
                                )
                            };
                            let h_w = onb.to_world(h_l);
                            let cos_i = dot3(wo, h_w).clamp(0.0, 1.0);
                            let f_r = fresnel_dielectric(cos_i, eta);

                            if rng.next_f32() < f_r {
                                // Fresnel reflection
                                let wi = norm3(reflect3(ray_d, h_w));
                                if dot3(wi, geo_n) <= 0.0 {
                                    ray_d = norm3(reflect3(ray_d, geo_n));
                                } else {
                                    ray_d = wi;
                                }
                                ray_o = add3(hit_pos, scale3(geo_n, 2.5e-4));
                            } else {
                                // Snell refraction
                                let sin2_t = eta * eta * (1.0 - cos_i * cos_i);
                                let cos_t = (1.0 - sin2_t).max(0.0).sqrt();
                                // wi = eta * ray_d + (eta * cos_i - cos_t) * h_w
                                let wi = norm3(add3(
                                    scale3(ray_d, eta),
                                    scale3(h_w, eta * cos_i - cos_t),
                                ));
                                // Apply per-interface color tint (sqrt so enter+exit equals base_color)
                                let tint = [
                                    albedo[0].clamp(0.04, 1.0).sqrt(),
                                    albedo[1].clamp(0.04, 1.0).sqrt(),
                                    albedo[2].clamp(0.04, 1.0).sqrt(),
                                ];
                                throughput = mul3(throughput, tint);
                                ray_d = wi;
                                ray_o = add3(hit_pos, scale3(geo_n, -3.5e-4));
                            }
                            continue;
                        }

                        // Opaque Principled Cook-Torrance BSDF
                        let f0_d = ((ior - 1.0) / (ior + 1.0)).powi(2);
                        let clearcoat = mat.clearcoat.clamp(0.0, 1.0);
                        let cc_rough = mat.clearcoat_roughness.clamp(0.02, 1.0);
                        let cc_alpha = (cc_rough * cc_rough).max(0.001);
                        let (w_diff, w_spec, w_cc) = lobe_weights(metallic, clearcoat);

                        // 1. Direct lighting (NEE)
                        let direct = eval_direct_lights(
                            &lights,
                            &bvh,
                            &materials,
                            hit_pos,
                            geo_n,
                            &onb,
                            wo_l,
                            albedo,
                            metallic,
                            alpha,
                            f0_d,
                            clearcoat,
                            cc_alpha,
                            w_diff,
                            w_spec,
                            w_cc,
                            &mut rng,
                        );
                        let direct_c = if bounce > 0 {
                            clamp_firefly(direct, 12.0)
                        } else {
                            clamp_firefly(direct, 40.0)
                        };
                        radiance = add3(radiance, mul3(throughput, direct_c));

                        // 2. Indirect bounce via mixture BSDF importance sampling
                        let u_lobe = rng.next_f32();
                        let u1 = rng.next_f32();
                        let u2 = rng.next_f32();

                        let wi_l = if u_lobe < w_diff {
                            sample_cosine_hemisphere(u1, u2)
                        } else if u_lobe < w_diff + w_spec {
                            let h = sample_ggx_vndf(
                                [wo_l[0], wo_l[1], wo_l[2].max(1e-4)],
                                alpha,
                                u1,
                                u2,
                            );
                            reflect3(neg3(wo_l), h)
                        } else {
                            let h = sample_ggx_vndf(
                                [wo_l[0], wo_l[1], wo_l[2].max(1e-4)],
                                cc_alpha,
                                u1,
                                u2,
                            );
                            reflect3(neg3(wo_l), h)
                        };

                        if wi_l[2] <= 1e-5 {
                            break;
                        }
                        let wi_w = norm3(onb.to_world(wi_l));
                        if dot3(wi_w, geo_n) <= 0.0 {
                            break;
                        }

                        let (brdf, pdf) = eval_principled_bsdf(
                            wo_l,
                            wi_l,
                            albedo,
                            metallic,
                            alpha,
                            f0_d,
                            clearcoat,
                            cc_alpha,
                            w_diff,
                            w_spec,
                            w_cc,
                        );
                        if pdf <= 1e-6 {
                            break;
                        }

                        let factor = wi_l[2] / pdf;
                        let step_weight = clamp_firefly(scale3(brdf, factor), 8.0);
                        throughput = mul3(throughput, step_weight);

                        // Russian Roulette path termination
                        if bounce >= 2 {
                            let p_survive = throughput[0]
                                .max(throughput[1])
                                .max(throughput[2])
                                .clamp(0.05, 0.95);
                            if rng.next_f32() > p_survive {
                                break;
                            }
                            throughput = scale3(throughput, 1.0 / p_survive);
                        }

                        ray_o = add3(hit_pos, scale3(geo_n, 2.5e-4));
                        ray_d = wi_w;
                    }

                    let clean = clamp_firefly(radiance, 45.0);
                    sum_rad = add3(sum_rad, clean);
                }

                let xi = px as usize;
                row_col[xi] = scale3(sum_rad, inv_spp);
                row_alb[xi] = scale3(sum_alb, inv_spp);
                if hit_count > 0 {
                    let n_len = dot3(sum_nrm, sum_nrm).sqrt();
                    row_nrm[xi] = if n_len > 1e-5 {
                        scale3(sum_nrm, 1.0 / n_len)
                    } else {
                        [0.0, 0.0, 0.0]
                    };
                    row_dep[xi] = sum_dep / hit_count as f32;
                }
            }
        });

    let final_hdr = if opts.denoise && w >= 4 && h >= 4 {
        let bufs = DenoiseBuffers {
            width: w,
            height: h,
            color: color_buf,
            albedo: albedo_buf,
            normal: normal_buf,
            depth: depth_buf,
        };
        denoise_atrous(&bufs, 4)
    } else {
        color_buf
    };

    let mut img = ImageBuffer::new(w, h, [0, 0, 0, 255]);
    img.rgba
        .par_chunks_mut(wu * 4)
        .enumerate()
        .for_each(|(y, out_row)| {
            let off = y * wu;
            for x in 0..wu {
                let px = hdr_to_rgba8(final_hdr[off + x], 0.78);
                let i = x * 4;
                out_row[i..i + 4].copy_from_slice(&px);
            }
        });

    img
}
