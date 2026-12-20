//! The uncoated dielectric exit normalization uses 16 cosine samples.
//! At a fixed angle E and S are linear in the same roughness coordinate,
//! so E*S is exactly quadratic. Integrate its Bernstein coefficients once
//! at each IOR knot. Reconstruct the same integral (including <E>, which
//! differs from the finer E_avg table) with two float4 reads and a scalar.
use crate::microfacet::{lerp_idx, tables, RES};

pub(super) fn append(tab: &mut Vec<f32>) {
    let t = tables();
    for r in 0..RES {
        let next = (r + 1).min(RES - 1);
        for z in 0..RES {
            let mut coeff = [0.; 4];
            for i in 0..16 {
                let mu = ((i as f32 + 0.5) / 16.).sqrt();
                let (a, b, u) = lerp_idx(mu.sqrt());
                let interp =
                    |v: &[f32], idx: usize, stride: usize| v[idx + a * stride] * (1. - u) + v[idx + b * stride] * u;
                let e = |r| interp(&t.e, r * RES, 1);
                let s = |r| interp(&t.s_ior, r * RES * RES + z, RES);
                let (e0, e1, s0, s1) = (e(r), e(next), s(r), s(next));
                coeff[0] += e0 / 16.;
                coeff[1] += e0 * s0 / 16.;
                coeff[2] += (e0 * s1 + e1 * s0) / 16.;
                coeff[3] += e1 * s1 / 16.;
            }
            tab.extend_from_slice(&coeff);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn integrates_ggx_without_resampling_the_roughness_or_ior_axis() {
        let mut v = Vec::new();
        append(&mut v);
        let t = tables();
        for i in 0..=256 {
            let alpha = (i as f32 / 256.).powi(2);
            let (a, b, u) = lerp_idx(alpha.sqrt());
            for eta in [1.0f32, 1.001, 1.15, 1.33, 1.45, 1.5, 1.8, 2.4, 5., 30., 1e6] {
                let (x, y, z) = lerp_idx(((eta - 1.) / (eta + 1.)).sqrt());
                let at = |r: usize, k: usize| v[(r * RES + x) * 4 + k] * (1. - z) + v[(r * RES + y) * 4 + k] * z;
                let e = at(a, 0) * (1. - u) + at(b, 0) * u;
                let es = at(a, 1) * (1. - u).powi(2) + at(a, 2) * u * (1. - u) + at(a, 3) * u * u;
                let mut brute = [0.; 2];
                for j in 0..16 {
                    let mu = ((j as f32 + 0.5) / 16.).sqrt();
                    let energy = t.e(alpha, mu).0;
                    brute[0] += energy / 16.;
                    brute[1] += energy * t.s_ior(alpha, mu, eta) / 16.;
                }
                assert!((brute[0] - e).abs() < 5e-7 && (brute[1] - es).abs() < 5e-7);
            }
        }
    }
}
