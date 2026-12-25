//! GGX microfacet building blocks matching Cycles' Principled BSDF (Blender 4.x/5.x).
//!
//! Cycles ships its energy-compensation / layering lookup tables only inside the host binary, so the
//! equivalent tables are integrated here once at start-up (a few ms, cached in a `OnceLock`):
//!   * `ggx_E(rough, mu)`        single-scatter GGX albedo (F = 1)           -> multiscatter energy scale
//!   * `ggx_Eavg(rough)`         cosine-weighted average of the above
//!   * `gen_schlick_ior_s(rough, mu, ior)`  normalised real-Fresnel reflectance of the lobe, used for
//!                               the layer albedo that attenuates the diffuse base below the specular.
//! Index mapping follows Cycles: rough = sqrt(alpha), y = sqrt(mu), z = sqrt(|(ior-1)/(ior+1)|).

use rayon::prelude::*;
use std::f32::consts::PI;
use std::sync::OnceLock;

/// The finite-width approximation to a delta GGX lobe must use the same
/// minimum alpha for sampling, BSDF evaluation and the sampling PDF.
pub const MIN_GGX_ALPHA: f32 = 1e-4;

#[inline]
pub fn ggx_alpha(alpha: f32) -> f32 {
    alpha.max(MIN_GGX_ALPHA)
}

#[inline]
pub fn ggx_d(cos_nh: f32, a2: f32) -> f32 {
    let c2 = (cos_nh * cos_nh).min(1.0);
    // The algebraically equivalent c²*(a²-1)+1 loses a² altogether
    // when alpha is tiny; at normal incidence D then blows up.
    let d = (1.0 - c2) + c2 * a2;
    a2 / (PI * d * d).max(1e-30)
}

/// Near a delta lobe, dot(N,H) rounds to 1 before the small angle
/// is actually zero. Recover sin²(theta) from the cross product.
#[inline]
pub fn ggx_d_at(n: [f32; 3], h: [f32; 3], a2: f32) -> f32 {
    let c = n[0] * h[0] + n[1] * h[1] + n[2] * h[2];
    if a2 >= 1e-4 {
        return ggx_d(c, a2);
    }
    let x = n[1] * h[2] - n[2] * h[1];
    let y = n[2] * h[0] - n[0] * h[2];
    let z = n[0] * h[1] - n[1] * h[0];
    let d = x * x + y * y + z * z + (c * c).min(1.0) * a2;
    a2 / (PI * d * d).max(1e-30)
}

#[inline]
pub fn ggx_lambda(cos: f32, a2: f32) -> f32 {
    let c2 = (cos * cos).max(1e-12);
    let tan2 = ((1.0 - c2) / c2).max(0.0);
    0.5 * ((1.0 + a2 * tan2).sqrt() - 1.0)
}

/// Exact unpolarised dielectric Fresnel. `eta` = n_transmitted / n_incident, `cos_i` >= 0.
/// Returns (F, cos_t); F = 1 on total internal reflection.
#[inline]
pub fn fresnel_dielectric(cos_i: f32, eta: f32) -> (f32, f32) {
    let ci = cos_i.clamp(0.0, 1.0);
    let sin_t2 = (1.0 - ci * ci) / (eta * eta);
    if sin_t2 >= 1.0 {
        return (1.0, 0.0);
    }
    let ct = (1.0 - sin_t2).sqrt();
    let rs = (ci - eta * ct) / (ci + eta * ct);
    let rp = (eta * ci - ct) / (eta * ci + ct);
    (0.5 * (rs * rs + rp * rp), ct)
}

#[inline]
pub fn f0_from_ior(ior: f32) -> f32 {
    let r = (ior - 1.0) / (ior + 1.0);
    r * r
}

/// Cycles `fresnel_dielectric_Fss` (average single-scatter Fresnel fit).
#[inline]
pub fn fresnel_dielectric_fss(eta: f32) -> f32 {
    if eta < 1.0 {
        0.997118 + eta * (0.1014 - eta * (0.965241 + eta * 0.130607))
    } else {
        (eta - 1.0) / (4.08567 + 1.00071 * eta)
    }
}

/// Visible-normal sampling (Dupuy & Benyoub 2023 spherical caps) in the local frame (N = +Z).
#[inline]
pub fn sample_vndf(wi: [f32; 3], alpha: f32, u1: f32, u2: f32) -> [f32; 3] {
    let vx = alpha * wi[0];
    let vy = alpha * wi[1];
    let vz = wi[2];
    let l = (vx * vx + vy * vy + vz * vz).sqrt().max(1e-12);
    let (vx, vy, vz) = (vx / l, vy / l, vz / l);
    let phi = 2.0 * PI * u1;
    let z = (1.0 - u2) * (1.0 + vz) - vz;
    let st = (1.0 - z * z).max(0.0).sqrt();
    let hx = st * phi.cos() + vx;
    let hy = st * phi.sin() + vy;
    let hz = z + vz;
    let mx = alpha * hx;
    let my = alpha * hy;
    let mz = hz.max(1e-7);
    let ml = (mx * mx + my * my + mz * mz).sqrt();
    [mx / ml, my / ml, mz / ml]
}

/// Anisotropic GGX VNDF sample (Heitz 2018, as Cycles `microfacet_ggx_sample_vndf`):
/// stretch the view by (alpha_x, alpha_y), sample the unit hemisphere, unstretch.
#[inline]
pub fn sample_vndf_aniso(wi: [f32; 3], ax: f32, ay: f32, u1: f32, u2: f32) -> [f32; 3] {
    let s = [ax * wi[0], ay * wi[1], wi[2]];
    let l = (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt().max(1e-12);
    let h = sample_vndf([s[0] / l, s[1] / l, s[2] / l], 1.0, u1, u2);
    let m = [ax * h[0], ay * h[1], h[2].max(0.0)];
    let ml = (m[0] * m[0] + m[1] * m[1] + m[2] * m[2]).sqrt().max(1e-12);
    [m[0] / ml, m[1] / ml, m[2] / ml]
}

/// Anisotropic GGX normal distribution for a half vector in the (T, B, N) frame.
#[inline]
pub fn ggx_d_aniso(h: [f32; 3], ax: f32, ay: f32) -> f32 {
    let x = h[0] / ax;
    let y = h[1] / ay;
    let k = x * x + y * y + h[2] * h[2];
    1.0 / (PI * ax * ay * k * k)
}

/// Anisotropic Smith GGX Lambda for a direction in the (T, B, N) frame.
#[inline]
pub fn ggx_lambda_aniso(w: [f32; 3], ax: f32, ay: f32) -> f32 {
    let z2 = (w[2] * w[2]).max(1e-12);
    let t = ((ax * w[0]).powi(2) + (ay * w[1]).powi(2)) / z2;
    0.5 * ((1.0 + t).sqrt() - 1.0)
}

pub(crate) const RES: usize = 16;
const N_SAMPLES: u32 = 256;

pub struct Tables {
    pub(crate) e: Vec<f32>,     // RES x RES       [rough][y]
    pub(crate) e_avg: Vec<f32>, // RES             [rough]
    pub(crate) s_ior: Vec<f32>, // RES x RES x RES [rough][y][z]
    /// Single-scatter GGX glass albedo (reflection + transmission, F_tint = 1) for eta >= 1.
    pub(crate) glass_e: Vec<f32>, // RES x RES x RES [rough][y][z]
    /// Single-scatter GGX glass albedo (reflection + transmission, F_tint = 1) for eta <= 1 (1/ior).
    pub(crate) glass_e_inv: Vec<f32>, // RES x RES x RES [rough][y][z]
    /// Cosine-weighted hemispherical average of glass_e for eta >= 1.
    pub(crate) glass_e_avg: Vec<f32>, // RES x RES       [rough][z]
    /// Cosine-weighted hemispherical average of glass_e_inv for eta <= 1.
    pub(crate) glass_e_inv_avg: Vec<f32>, // RES x RES   [rough][z]
}

pub(crate) fn radical_inverse2(mut i: u32) -> f32 {
    i = i.reverse_bits();
    (i >> 8) as f32 * (1.0 / 16_777_216.0)
}

fn build_tables() -> Tables {
    let idx_to_alpha = |ri: usize| {
        let r = ri as f32 / (RES - 1) as f32;
        ggx_alpha(r * r)
    };
    let idx_to_mu = |yi: usize| {
        let y = yi as f32 / (RES - 1) as f32;
        (y * y).clamp(1e-4, 1.0)
    };
    let idx_to_ior = |zi: usize| {
        let z = zi as f32 / (RES - 1) as f32;
        let q = (z * z).min(0.9999);
        (1.0 + q) / (1.0 - q)
    };
    // e[r][y], real-Fresnel s_ior[r][y][z], and glass single-scatter albedo (eta>=1 & eta<=1) in one pass.
    let rows: Vec<(f32, Vec<f32>, Vec<f32>, Vec<f32>)> = (0..RES * RES)
        .into_par_iter()
        .map(|k| {
            let ri = k / RES;
            let yi = k % RES;
            let alpha = idx_to_alpha(ri);
            let a2 = alpha * alpha;
            let mu = idx_to_mu(yi);
            let wi = [(1.0 - mu * mu).max(0.0).sqrt(), 0.0, mu];
            let li = ggx_lambda(mu, a2);
            let mut e_sum = 0.0f64;
            let mut f_sum = vec![0.0f64; RES];
            let mut ge_in = vec![0.0f64; RES];
            let mut ge_out = vec![0.0f64; RES];
            for s in 0..N_SAMPLES {
                let u1 = (s as f32 + 0.5) / N_SAMPLES as f32;
                let u2 = radical_inverse2(s);
                let h = sample_vndf(wi, alpha, u1, u2);
                let cos_hi = wi[0] * h[0] + wi[1] * h[1] + wi[2] * h[2];
                if cos_hi <= 0.0 {
                    continue;
                }
                let wo_z = 2.0 * cos_hi * h[2] - wi[2];
                let wr = if wo_z > 0.0 {
                    let lo = ggx_lambda(wo_z, a2);
                    ((1.0 + li) / (1.0 + li + lo)) as f64
                } else {
                    0.0
                };
                e_sum += wr;
                for zi in 0..RES {
                    let ior = idx_to_ior(zi);
                    // Entering: eta = ior >= 1
                    let (f_in, ct_in) = fresnel_dielectric(cos_hi, ior);
                    f_sum[zi] += wr * f_in as f64;
                    let wt_in = if f_in < 1.0 {
                        let inv_eta = 1.0 / ior;
                        let tz = h[2] * (cos_hi * inv_eta - ct_in) - wi[2] * inv_eta;
                        if tz < 0.0 {
                            let lo_t = ggx_lambda(-tz, a2);
                            ((1.0 + li) / (1.0 + li + lo_t)) as f64
                        } else {
                            0.0
                        }
                    } else {
                        0.0
                    };
                    ge_in[zi] += (f_in as f64) * wr + (1.0 - f_in as f64) * wt_in;

                    // Exiting: eta = 1 / ior <= 1
                    let eta_out = 1.0 / ior;
                    let (f_out, ct_out) = fresnel_dielectric(cos_hi, eta_out);
                    let wt_out = if f_out < 1.0 {
                        let tz = h[2] * (cos_hi * ior - ct_out) - wi[2] * ior;
                        if tz < 0.0 {
                            let lo_t = ggx_lambda(-tz, a2);
                            ((1.0 + li) / (1.0 + li + lo_t)) as f64
                        } else {
                            0.0
                        }
                    } else {
                        0.0
                    };
                    ge_out[zi] += (f_out as f64) * wr + (1.0 - f_out as f64) * wt_out;
                }
            }
            let inv_n = 1.0 / N_SAMPLES as f64;
            let e = (e_sum * inv_n) as f32;
            let s_row: Vec<f32> = (0..RES)
                .map(|zi| {
                    let ior = idx_to_ior(zi);
                    let f0 = f0_from_ior(ior);
                    if e_sum <= 0.0 || f0 >= 0.9999 {
                        return 0.0;
                    }
                    let favg = (f_sum[zi] / e_sum) as f32;
                    ((favg - f0) / (1.0 - f0)).clamp(0.0, 1.0)
                })
                .collect();
            let gi_row: Vec<f32> = ge_in.iter().map(|&v| ((v * inv_n) as f32).clamp(1e-3, 1.0)).collect();
            let go_row: Vec<f32> = ge_out.iter().map(|&v| ((v * inv_n) as f32).clamp(1e-3, 1.0)).collect();
            (e.clamp(1e-4, 1.0), s_row, gi_row, go_row)
        })
        .collect();
    let mut e = vec![0.0f32; RES * RES];
    let mut s_ior = vec![0.0f32; RES * RES * RES];
    let mut glass_e = vec![0.0f32; RES * RES * RES];
    let mut glass_e_inv = vec![0.0f32; RES * RES * RES];
    for (k, (ev, srow, gi, go)) in rows.into_iter().enumerate() {
        e[k] = ev;
        s_ior[k * RES..(k + 1) * RES].copy_from_slice(&srow);
        glass_e[k * RES..(k + 1) * RES].copy_from_slice(&gi);
        glass_e_inv[k * RES..(k + 1) * RES].copy_from_slice(&go);
    }
    // E_avg = 2 * integral E(mu) mu dmu, integrate over mu with fine resolution using the bilinear table
    let mut e_avg = vec![0.0f32; RES];
    let mut glass_e_avg = vec![0.0f32; RES * RES];
    let mut glass_e_inv_avg = vec![0.0f32; RES * RES];
    for ri in 0..RES {
        let n = 64;
        let mut acc = 0.0f32;
        for k in 0..n {
            let mu = (k as f32 + 0.5) / n as f32;
            let y = mu.sqrt() * (RES - 1) as f32;
            let i0 = (y as usize).min(RES - 1);
            let i1 = (i0 + 1).min(RES - 1);
            let t = y - i0 as f32;
            let ev = e[ri * RES + i0] * (1.0 - t) + e[ri * RES + i1] * t;
            acc += 2.0 * ev * mu / n as f32;
        }
        e_avg[ri] = acc.clamp(1e-4, 1.0);
        for zi in 0..RES {
            let mut acc_in = 0.0f32;
            let mut acc_out = 0.0f32;
            for k in 0..n {
                let mu = (k as f32 + 0.5) / n as f32;
                let y = mu.sqrt() * (RES - 1) as f32;
                let i0 = (y as usize).min(RES - 1);
                let i1 = (i0 + 1).min(RES - 1);
                let t = y - i0 as f32;
                let v_in = glass_e[(ri * RES + i0) * RES + zi] * (1.0 - t) + glass_e[(ri * RES + i1) * RES + zi] * t;
                let v_out =
                    glass_e_inv[(ri * RES + i0) * RES + zi] * (1.0 - t) + glass_e_inv[(ri * RES + i1) * RES + zi] * t;
                acc_in += 2.0 * v_in * mu / n as f32;
                acc_out += 2.0 * v_out * mu / n as f32;
            }
            glass_e_avg[ri * RES + zi] = acc_in.clamp(1e-3, 1.0);
            glass_e_inv_avg[ri * RES + zi] = acc_out.clamp(1e-3, 1.0);
        }
    }
    Tables {
        e,
        e_avg,
        s_ior,
        glass_e,
        glass_e_inv,
        glass_e_avg,
        glass_e_inv_avg,
    }
}

fn load_cached_tables() -> Option<Tables> {
    let count = RES * RES + RES + RES * RES * RES * 3 + RES * RES * 2;
    let floats = crate::lazy_table::read_floats(&crate::lazy_table::cache_path("base"), count)?;
    let mut off = 0;
    let mut take = |n: usize| -> Vec<f32> {
        let s = floats[off..off + n].to_vec();
        off += n;
        s
    };
    Some(Tables {
        e: take(RES * RES),
        e_avg: take(RES),
        s_ior: take(RES * RES * RES),
        glass_e: take(RES * RES * RES),
        glass_e_inv: take(RES * RES * RES),
        glass_e_avg: take(RES * RES),
        glass_e_inv_avg: take(RES * RES),
    })
}

fn save_cached_tables(t: &Tables) {
    let total = t.e.len()
        + t.e_avg.len()
        + t.s_ior.len()
        + t.glass_e.len()
        + t.glass_e_inv.len()
        + t.glass_e_avg.len()
        + t.glass_e_inv_avg.len();
    let mut data = Vec::with_capacity(total);
    for slice in [
        &t.e[..],
        &t.e_avg[..],
        &t.s_ior[..],
        &t.glass_e[..],
        &t.glass_e_inv[..],
        &t.glass_e_avg[..],
        &t.glass_e_inv_avg[..],
    ] {
        data.extend_from_slice(slice);
    }
    crate::lazy_table::save_floats(&crate::lazy_table::cache_path("base"), &data);
}

#[inline]
pub fn tables() -> &'static Tables {
    static T: OnceLock<Tables> = OnceLock::new();
    crate::lazy_table::load_or_build(&T, load_cached_tables, build_tables, save_cached_tables)
}

#[inline]
pub(crate) fn lerp_idx(x: f32) -> (usize, usize, f32) {
    let x = x.clamp(0.0, 1.0) * (RES - 1) as f32;
    let i0 = (x as usize).min(RES - 1);
    let i1 = (i0 + 1).min(RES - 1);
    (i0, i1, x - i0 as f32)
}

// Both the builder and disk reader validate the fixed table shapes. Expose those
// lengths to the optimizer once per lookup, before interpolating up to eight taps.
impl Tables {
    /// Single-scatter albedo E(alpha, mu) and its average E_avg(alpha).
    #[inline(always)]
    pub fn e(&self, alpha: f32, mu: f32) -> (f32, f32) {
        let (r0, r1, tr) = lerp_idx(alpha.max(0.0).sqrt());
        let (y0, y1, ty) = lerp_idx(mu.max(0.0).sqrt());
        let e = self.e.first_chunk::<{ RES * RES }>().unwrap();
        let avg = self.e_avg.first_chunk::<RES>().unwrap();
        let g = |r: usize, y: usize| e[r * RES + y];
        let a = g(r0, y0) * (1.0 - ty) + g(r0, y1) * ty;
        let b = g(r1, y0) * (1.0 - ty) + g(r1, y1) * ty;
        let e = a * (1.0 - tr) + b * tr;
        let ea = avg[r0] * (1.0 - tr) + avg[r1] * tr;
        (e, ea)
    }

    /// Cycles `ggx_gen_schlick_ior_s`: reflectance = mix(F0, 1, s).
    #[inline(always)]
    pub fn s_ior(&self, alpha: f32, mu: f32, ior: f32) -> f32 {
        let (r0, r1, tr) = lerp_idx(alpha.max(0.0).sqrt());
        let (y0, y1, ty) = lerp_idx(mu.max(0.0).sqrt());
        let (z0, z1, tz) = lerp_idx(((ior - 1.0) / (ior + 1.0)).abs().sqrt());
        let s = self.s_ior.first_chunk::<{ RES * RES * RES }>().unwrap();
        let g = |r: usize, y: usize, z: usize| s[(r * RES + y) * RES + z];
        let mut acc = 0.0;
        for (r, wr) in [(r0, 1.0 - tr), (r1, tr)] {
            for (y, wy) in [(y0, 1.0 - ty), (y1, ty)] {
                for (z, wz) in [(z0, 1.0 - tz), (z1, tz)] {
                    acc += g(r, y, z) * wr * wy * wz;
                }
            }
        }
        acc
    }

    /// Single-scatter GGX glass albedo E_glass(alpha, mu, eta) and its hemispherical average.
    /// `eta` is the relative IOR (`ior` when entering, `1/ior` when exiting).
    #[inline]
    pub fn glass_e(&self, alpha: f32, mu: f32, eta: f32) -> (f32, f32) {
        let (tbl, tbl_avg) = if eta >= 1.0 {
            (&self.glass_e, &self.glass_e_avg)
        } else {
            (&self.glass_e_inv, &self.glass_e_inv_avg)
        };
        let (e, avg) = sample_glass_table(alpha, mu, eta, tbl, tbl_avg);
        (e.clamp(1e-3, 1.), avg.clamp(1e-3, 1.))
    }
}

#[inline]
pub(crate) fn sample_glass_table(alpha: f32, mu: f32, eta: f32, tbl: &[f32], tbl_avg: &[f32]) -> (f32, f32) {
    let tbl = tbl.first_chunk::<{ RES * RES * RES }>().unwrap();
    let tbl_avg = tbl_avg.first_chunk::<{ RES * RES }>().unwrap();
    let (r0, r1, tr) = lerp_idx(alpha.max(0.0).sqrt());
    let (y0, y1, ty) = lerp_idx(mu.max(0.0).sqrt());
    let (z0, z1, tz) = lerp_idx(((eta - 1.0) / (eta + 1.0)).abs().sqrt());
    let mut acc = 0.0f32;
    for (r, wr) in [(r0, 1.0 - tr), (r1, tr)] {
        for (y, wy) in [(y0, 1.0 - ty), (y1, ty)] {
            for (z, wz) in [(z0, 1.0 - tz), (z1, tz)] {
                acc += tbl[(r * RES + y) * RES + z] * wr * wy * wz;
            }
        }
    }
    let mut avg = 0.0f32;
    for (r, wr) in [(r0, 1.0 - tr), (r1, tr)] {
        for (z, wz) in [(z0, 1.0 - tz), (z1, tz)] {
            avg += tbl_avg[r * RES + z] * wr * wz;
        }
    }
    (acc, avg)
}

/// Directional deficit left on the reflection side after correcting GGX transmission.
/// Stored separately from the product LUT so that product kernels and the existing
/// cache have exactly their previous layout. Packed as the two 3-D tables followed
/// by their two cosine-weighted means, in the same order as glass_e.
#[inline]
pub(crate) fn reflection_tables() -> &'static [f32] {
    static DATA: OnceLock<Vec<f32>> = OnceLock::new();
    crate::lazy_table::cached_floats(&DATA, "reflection", 2 * RES * RES * (RES + 1), || {
        let tab = tables();
        let cells = 2 * RES * RES * RES;
        let axis = |p: usize| (p as f32 / (RES - 1) as f32).powi(2);
        let eta: [f32; RES] = std::array::from_fn(|z| (1. + axis(z)) / (1. - axis(z)).max(1e-4));
        let mut data = vec![0.; cells];
        data.par_chunks_mut(RES).enumerate().for_each(|(i, row)| {
            let r = (i / RES) % RES;
            if r == 0 {
                return;
            }
            let a = axis(r);
            let mu = axis(i % RES).max(1e-4);
            if i < RES * RES {
                // Outside, restore the reflected share R / (R+T) of the missing
                // flux. R is the unnormalised Fresnel-weighted reflection integral.
                let e = tab.e(a, mu).0;
                for z in 1..RES {
                    let ef = tab.glass_e(a, mu, eta[z]).0;
                    let f0 = f0_from_ior(eta[z]);
                    let refl = e * (f0 + (1. - f0) * tab.s_ior(a, mu, eta[z]));
                    row[z] = (refl / ef).min(1.) * (1. - ef);
                }
                return;
            }
            // Inside, integrate the reverse transmission correction. VNDF
            // directions only depend on roughness and angle. Reuse each one
            // across all IORs while summing each cell in its original order.
            let wi = [(1. - mu * mu).sqrt(), 0., mu];
            let li = ggx_lambda(mu, a * a);
            const N: u32 = 1024;
            for k in 0..N {
                let h = sample_vndf(wi, a, (k as f32 + 0.5) / N as f32, radical_inverse2(k));
                let ci = wi[0] * h[0] + wi[2] * h[2];
                if ci <= 0. {
                    continue;
                }
                for z in 1..RES {
                    let eta = eta[z];
                    let (f, ct) = fresnel_dielectric(ci, 1. / eta);
                    let out = mu * eta - h[2] * (ci * eta - ct);
                    if f >= 1. || out <= 0. {
                        continue;
                    }
                    let g = (1. + li) / (1. + li + ggx_lambda(out, a * a));
                    let t = tab.glass_e(a, out, eta).0;
                    row[z] += (1. - f) * g * (1. / t - 1.);
                }
            }
            for z in 1..RES {
                row[z] = (1. - tab.glass_e(a, mu, 1. / eta[z]).0 - row[z] / N as f32).max(0.);
            }
        });
        for i in 0..2 * RES * RES {
            let base = (i / RES) * (RES * RES) + i % RES;
            // The LUT is linear between knots in sqrt(mu). Integrate
            // exactly with respect to 2*mu dmu = 4*x^3 dx.
            let mut avg = 0.;
            for y in 0..RES - 1 {
                let x0 = y as f64 / (RES - 1) as f64;
                let x1 = (y + 1) as f64 / (RES - 1) as f64;
                let f0 = data[base + y * RES] as f64;
                let f1 = data[base + (y + 1) * RES] as f64;
                let slope = (f1 - f0) / (x1 - x0);
                avg += (f0 - x0 * slope) * (x1.powi(4) - x0.powi(4)) + 0.8 * slope * (x1.powi(5) - x0.powi(5));
            }
            data.push(avg as f32);
        }
        data
    })
}

pub(crate) fn glass_reflection_loss(alpha: f32, mu: f32, eta: f32) -> (f32, f32) {
    let tab = reflection_tables();
    let off = usize::from(eta < 1.);
    let start = off * RES * RES * RES;
    let means = (2 * RES + off) * RES * RES;
    sample_glass_table(alpha, mu, eta, &tab[start..], &tab[means..])
}

/// Multiscatter GGX energy multiplier on the single-scatter lobe (Cycles `microfacet_ggx_preserve_energy`
/// with the darkening term folded in): 1 + Fms * (1 - E) / E.
#[inline]
pub fn energy_multiplier(alpha: f32, mu: f32, fss: [f32; 3]) -> [f32; 3] {
    let (e, e_avg) = tables().e(alpha, mu);
    let missing = (1.0 - e) / e;
    let mut out = [1.0f32; 3];
    for k in 0..3 {
        let f = fss[k];
        let fms = f * e_avg / (1.0 - f * (1.0 - e_avg)).max(1e-6);
        out[k] = 1.0 + fms * missing;
    }
    out
}

/// Multiscatter GGX energy compensation for dielectric glass (entering `eta >= 1` or exiting `eta < 1`).
/// Restores missing energy on rough glass to match Cycles' Multiscatter GGX glass BSDF.
#[inline]
pub fn glass_energy_multiplier(alpha: f32, mu: f32, eta: f32, tint_t: [f32; 3]) -> [f32; 3] {
    let fss = fresnel_dielectric_fss(eta);
    cycles_glass_multiplier(alpha, mu, eta, tint_t.map(|x| x + (1. - x) * fss))
}

/// Cycles 5.3 uses the transmission tint for the entire microfacet Fss.
pub fn cycles_glass_multiplier(alpha: f32, mu: f32, eta: f32, tint_t: [f32; 3]) -> [f32; 3] {
    if alpha <= 1e-4 {
        return [1.0; 3];
    }
    let (e, e_avg) = tables().glass_e(alpha, mu, eta);
    let missing = (1.0 - e) / e;
    let mut out = [1.0f32; 3];
    for k in 0..3 {
        let c = tint_t[k];
        let fms = c * e_avg / (1.0 - c * (1.0 - e_avg)).max(1e-6);
        out[k] = 1.0 + fms * missing;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ggx_smooth_peak_and_sub_float_angle_remain_finite() {
        for raw_alpha in [0.0, 1e-6, 1e-4, 4e-4, 0.01, 0.5] {
            let alpha = ggx_alpha(raw_alpha);
            let a2 = alpha * alpha;
            let exact = 1.0 / (PI * a2);
            let peak = ggx_d(1.0, a2);
            assert!((peak / exact - 1.0).abs() < 1e-6, "{alpha}: {peak} vs {exact}");
            let n = [0.0, 0.0, 1.0];
            assert!((ggx_d_at(n, n, a2) / exact - 1.0).abs() < 1e-6);
        }
        // sin(theta) = alpha; dot(N,H)=1 at f32 precision for alpha=1e-4.
        let a = MIN_GGX_ALPHA;
        let a2 = a * a;
        let h = [a, 0.0, (1.0 - a2).sqrt()];
        let d = ggx_d_at([0.0, 0.0, 1.0], h, a2);
        let exact = 1.0 / (PI * a2 * (2.0 - a2).powi(2));
        assert!((d / exact - 1.0).abs() < 1e-5, "{d} vs {exact}");
    }

    #[test]
    fn dielectric_fresnel_obeys_reciprocity_and_total_internal_reflection() {
        let eta = 1.52;
        let (f, ct) = fresnel_dielectric(0.8, eta);
        let (fr, recovered_ci) = fresnel_dielectric(ct, 1.0 / eta);
        assert!((recovered_ci - 0.8).abs() < 1e-6);
        assert!((f - fr).abs() < 1e-6);
        let inv = 1.0 / eta;
        let critical_cos = (1.0 - inv * inv).sqrt();
        assert_eq!(fresnel_dielectric(critical_cos - 1e-3, inv), (1.0, 0.0));
        let (f, ct) = fresnel_dielectric(critical_cos + 1e-3, inv);
        assert!(f < 1.0 && ct > 0.0);
    }

    #[test]
    fn anisotropic_ggx_is_normalised_and_reduces_to_isotropic() {
        // Projected-area normalisation: integral of D(h) * h.z over the hemisphere = 1.
        for (ax, ay) in [(0.18f32, 0.083f32), (0.5, 0.2), (0.3, 0.3)] {
            let (nt, np) = (400, 400);
            let mut sum = 0.0f64;
            for i in 0..nt {
                let th = (i as f32 + 0.5) / nt as f32 * std::f32::consts::FRAC_PI_2;
                for j in 0..np {
                    let ph = (j as f32 + 0.5) / np as f32 * 2.0 * PI;
                    let h = [th.sin() * ph.cos(), th.sin() * ph.sin(), th.cos()];
                    let dw = th.sin() * (std::f32::consts::FRAC_PI_2 / nt as f32) * (2.0 * PI / np as f32);
                    sum += (ggx_d_aniso(h, ax, ay) * h[2] * dw) as f64;
                }
            }
            assert!((sum - 1.0).abs() < 0.02, "{ax} {ay}: {sum}");
        }
        let h = [0.3f32, 0.2, (1.0f32 - 0.13).sqrt()];
        let a = 0.25f32;
        assert!((ggx_d_aniso(h, a, a) - ggx_d(h[2], a * a)).abs() < 1e-3 * ggx_d(h[2], a * a));
        let w = [0.6f32, 0.0, 0.8];
        assert!((ggx_lambda_aniso(w, a, a) - ggx_lambda(0.8, a * a)).abs() < 1e-5);
        // Equal alphas: the stretched sampler equals the isotropic one.
        let wi = [0.3f32, -0.2, 0.93];
        let (s1, s2) = (sample_vndf_aniso(wi, a, a, 0.3, 0.7), sample_vndf(wi, a, 0.3, 0.7));
        assert!(s1.iter().zip(s2).all(|(x, y)| (x - y).abs() < 1e-5));
    }

    #[test]
    fn table_lookup_matches_flat_storage_at_knots_and_between_cells() {
        let t = tables();
        let axis = |x| {
            let (a, b, f) = lerp_idx(x);
            [(a, 1.0 - f), (b, f)]
        };
        for alpha in [0.0_f32, 0.03, 0.45, 1., 1.2] {
            for mu in [0.0_f32, 0.17, 0.8, 1.] {
                let r = axis(alpha.sqrt());
                let y = axis(mu.sqrt());
                let mut energy = 0.;
                let mut mean = 0.;
                for (i, wi) in r {
                    mean += t.e_avg[i] * wi;
                    energy += (t.e[i * RES + y[0].0] * y[0].1 + t.e[i * RES + y[1].0] * y[1].1) * wi;
                }
                assert_eq!(t.e(alpha, mu), (energy, mean));
                for eta in [0.0_f32, 0.67, 1., 1.49, 2.3] {
                    let z = axis(((eta - 1.) / (eta + 1.)).abs().sqrt());
                    let interpolate = |data: &[f32]| {
                        let mut sum = 0.;
                        for (i, wi) in r {
                            for (j, wj) in y {
                                for (k, wk) in z {
                                    sum += data[i * RES * RES + j * RES + k] * wi * wj * wk;
                                }
                            }
                        }
                        sum
                    };
                    assert_eq!(t.s_ior(alpha, mu, eta), interpolate(&t.s_ior));
                    let (table, avg) = if eta >= 1. {
                        (&t.glass_e, &t.glass_e_avg)
                    } else {
                        (&t.glass_e_inv, &t.glass_e_inv_avg)
                    };
                    let mut expected = 0.;
                    for (i, wi) in r {
                        for (k, wk) in z {
                            expected += avg[i * RES + k] * wi * wk;
                        }
                    }
                    assert_eq!(
                        sample_glass_table(alpha, mu, eta, table, avg),
                        (interpolate(table), expected)
                    );
                }
            }
        }
    }

    #[test]
    fn tables_behave() {
        let t = tables();
        // smooth surfaces conserve energy, rough ones lose some
        let (e_smooth, _) = t.e(0.001, 0.8);
        let (e_rough, ea) = t.e(1.0, 0.8);
        assert!(e_smooth > 0.98, "E smooth {e_smooth}");
        // independent Monte Carlo: E(alpha=1, mu=0.8) = 0.351
        assert!((e_rough - 0.351).abs() < 0.01, "E rough {e_rough}");
        assert!(ea > 0.3 && ea < 1.0);
        // real Fresnel reflectance of a smooth lobe at normal incidence ~ F0, grazing -> 1
        let s_n = t.s_ior(0.001, 1.0, 1.5);
        let s_g = t.s_ior(0.001, 0.01, 1.5);
        assert!(s_n < 0.02, "s normal {s_n}");
        assert!(s_g > 0.5, "s grazing {s_g}");
        let (f, _) = fresnel_dielectric(1.0, 1.5);
        assert!((f - 0.04).abs() < 1e-3);
    }
}
