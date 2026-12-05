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

#[inline]
pub fn ggx_d(cos_nh: f32, a2: f32) -> f32 {
    let c2 = cos_nh * cos_nh;
    let d = c2 * (a2 - 1.0) + 1.0;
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

const RES: usize = 16;
const N_SAMPLES: u32 = 256;

pub struct Tables {
    pub(crate) e: Vec<f32>,       // RES x RES       [rough][y]
    pub(crate) e_avg: Vec<f32>,   // RES             [rough]
    pub(crate) s_ior: Vec<f32>,   // RES x RES x RES [rough][y][z]
}

fn radical_inverse2(mut i: u32) -> f32 {
    i = i.reverse_bits();
    (i >> 8) as f32 * (1.0 / 16_777_216.0)
}

fn build_tables() -> Tables {
    let idx_to_alpha = |ri: usize| {
        let r = ri as f32 / (RES - 1) as f32;
        (r * r).max(1e-4)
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
    // e[r][y] and the real-Fresnel weighted integral for every ior in one pass.
    let rows: Vec<(f32, Vec<f32>)> = (0..RES * RES)
        .into_par_iter()
        .map(|k| {
            let ri = k / RES;
            let yi = k % RES;
            let alpha = idx_to_alpha(ri);
            let a2 = alpha * alpha;
            let mu = idx_to_mu(yi);
            let wi = [(1.0 - mu * mu).max(0.0).sqrt(), 0.0, mu];
            let mut e_sum = 0.0f64;
            let mut f_sum = vec![0.0f64; RES];
            for s in 0..N_SAMPLES {
                let u1 = (s as f32 + 0.5) / N_SAMPLES as f32;
                let u2 = radical_inverse2(s);
                let h = sample_vndf(wi, alpha, u1, u2);
                let cos_hi = wi[0] * h[0] + wi[1] * h[1] + wi[2] * h[2];
                if cos_hi <= 0.0 {
                    continue;
                }
                let wo = [2.0 * cos_hi * h[0] - wi[0], 2.0 * cos_hi * h[1] - wi[1], 2.0 * cos_hi * h[2] - wi[2]];
                if wo[2] <= 0.0 {
                    continue;
                }
                let li = ggx_lambda(mu, a2);
                let lo = ggx_lambda(wo[2], a2);
                let w = ((1.0 + li) / (1.0 + li + lo)) as f64; // G2/G1
                e_sum += w;
                for zi in 0..RES {
                    let (f, _) = fresnel_dielectric(cos_hi, idx_to_ior(zi));
                    f_sum[zi] += w * f as f64;
                }
            }
            let e = (e_sum / N_SAMPLES as f64) as f32;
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
            (e.clamp(1e-4, 1.0), s_row)
        })
        .collect();
    let mut e = vec![0.0f32; RES * RES];
    let mut s_ior = vec![0.0f32; RES * RES * RES];
    for (k, (ev, srow)) in rows.into_iter().enumerate() {
        e[k] = ev;
        s_ior[k * RES..(k + 1) * RES].copy_from_slice(&srow);
    }
    // E_avg = 2 * integral E(mu) mu dmu, integrate over mu with fine resolution using the bilinear table
    let mut e_avg = vec![0.0f32; RES];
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
    }
    Tables { e, e_avg, s_ior }
}

pub fn tables() -> &'static Tables {
    static T: OnceLock<Tables> = OnceLock::new();
    T.get_or_init(build_tables)
}

#[inline]
fn lerp_idx(x: f32) -> (usize, usize, f32) {
    let x = x.clamp(0.0, 1.0) * (RES - 1) as f32;
    let i0 = (x as usize).min(RES - 1);
    let i1 = (i0 + 1).min(RES - 1);
    (i0, i1, x - i0 as f32)
}

impl Tables {
    /// Single-scatter albedo E(alpha, mu) and its average E_avg(alpha).
    #[inline]
    pub fn e(&self, alpha: f32, mu: f32) -> (f32, f32) {
        let (r0, r1, tr) = lerp_idx(alpha.max(0.0).sqrt());
        let (y0, y1, ty) = lerp_idx(mu.max(0.0).sqrt());
        let g = |r: usize, y: usize| self.e[r * RES + y];
        let a = g(r0, y0) * (1.0 - ty) + g(r0, y1) * ty;
        let b = g(r1, y0) * (1.0 - ty) + g(r1, y1) * ty;
        let e = a * (1.0 - tr) + b * tr;
        let ea = self.e_avg[r0] * (1.0 - tr) + self.e_avg[r1] * tr;
        (e, ea)
    }

    /// Cycles `ggx_gen_schlick_ior_s`: reflectance = mix(F0, 1, s).
    #[inline]
    pub fn s_ior(&self, alpha: f32, mu: f32, ior: f32) -> f32 {
        let (r0, r1, tr) = lerp_idx(alpha.max(0.0).sqrt());
        let (y0, y1, ty) = lerp_idx(mu.max(0.0).sqrt());
        let (z0, z1, tz) = lerp_idx(((ior - 1.0) / (ior + 1.0)).abs().sqrt());
        let g = |r: usize, y: usize, z: usize| self.s_ior[(r * RES + y) * RES + z];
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

#[cfg(test)]
mod tests {
    use super::*;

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
