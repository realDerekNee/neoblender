//! Reciprocal directional energy correction for *isotropic* conductors.
//!
//! Multiplying the single-scattering distribution by an incident-only gain
//! violates reciprocity. Adding a broad diffuse lobe instead changes the
//! shape of reflected light, especially for a small emitter. Here a diagonal
//! scaling s(i) s(o) of the original GGX kernel simultaneously preserves its
//! support, enforces reciprocity, and targets the desired directional power.
//! The existing VNDF/cosine mixture remains an unbiased sampling proposal.
use crate::microfacet::{energy_multiplier, ggx_lambda, lerp_idx, radical_inverse2, sample_vndf, RES};
use rayon::prelude::*;
use std::sync::OnceLock;

type Matrix = [[f32; RES]; RES];

fn axis(i: usize) -> f32 {
    (i as f32 / (RES - 1) as f32).powi(2)
}

fn solve(r: usize) -> Matrix {
    if r == 0 {
        return [[1.; RES]; RES];
    }
    let a = axis(r);
    // For Schlick, f is affine in F0. Build the two endpoint integrals just
    // once. Each exit contributes to the two interpolation knots of sqrt(mu).
    let mut black = [[0_f32; RES]; RES];
    let mut white = black;
    const N: u32 = 4096;
    for i in 0..RES {
        let mu = axis(i).max(1e-4);
        let wi = [(1. - mu * mu).sqrt(), 0., mu];
        let li = ggx_lambda(mu, a * a);
        for k in 0..N {
            let h = sample_vndf(wi, a, (k as f32 + 0.5) / N as f32, radical_inverse2(k));
            let ci = wi[0] * h[0] + mu * h[2];
            let out = 2. * ci * h[2] - mu;
            if ci <= 0. || out <= 0. {
                continue;
            }
            let g = (1. + li) / (1. + li + ggx_lambda(out, a * a));
            let schlick = (1. - ci).clamp(0., 1.).powi(5);
            let (j, l, t) = lerp_idx(out.sqrt());
            for (o, w) in [(j, 1. - t), (l, t)] {
                white[i][o] += g * w;
                black[i][o] += g * w * schlick;
            }
        }
    }
    let mut result = [[1.; RES]; RES];
    for z in 0..RES {
        let color = axis(z);
        let fss = color + (1. - color) / 21.;
        let mut kernel = [[0_f32; RES]; RES];
        let mut goal = [0.; RES];
        for i in 0..RES {
            for j in 0..RES {
                kernel[i][j] = (1. - color) * black[i][j] + color * white[i][j];
            }
            let row = kernel[i].iter().sum::<f32>();
            let gain = energy_multiplier(a, axis(i), [fss; 3])[0];
            goal[i] = (row * gain).min(N as f32);
        }
        let mut s = [1.; RES];
        // Symmetric matrix scaling. For a diagonal kernel one iteration
        // suffices; the square root damps the updates for wider reflections.
        for _ in 0..24 {
            s = std::array::from_fn(|i| {
                let marginal: f32 = kernel[i].iter().zip(s).map(|(k, x)| k * x).sum();
                if marginal > 0. {
                    (s[i] * goal[i] / marginal).sqrt()
                } else {
                    1.
                }
            });
        }
        for i in 0..RES {
            result[i][z] = s[i];
        }
    }
    result
}

#[inline]
pub(crate) fn data() -> &'static [f32] {
    static DATA: OnceLock<Vec<f32>> = OnceLock::new();
    crate::lazy_table::cached_floats(&DATA, "conductor", RES * RES * RES, || {
        let rows: Vec<Matrix> = (0..RES).into_par_iter().map(solve).collect();
        rows.into_flattened().into_flattened()
    })
}

#[cfg(any(test, target_os = "macos"))]
pub(crate) fn gain(alpha: f32, mu: f32, color: [f32; 3]) -> [f32; 3] {
    gains(alpha, [mu], color)[0]
}

// Both legs of s(i) s(o) use the same roughness and tint. Build their
// interpolation coordinates once, keeping the order of each sum unchanged.
#[inline]
pub(super) fn gains<const N: usize>(alpha: f32, mus: [f32; N], color: [f32; 3]) -> [[f32; 3]; N] {
    let table = data().first_chunk::<{ RES * RES * RES }>().unwrap();
    let (r0, r1, tr) = lerp_idx(alpha.sqrt());
    let tint = color.map(|f| lerp_idx(f.sqrt()));
    mus.map(|mu| {
        let (y0, y1, ty) = lerp_idx(mu.max(0.).sqrt());
        tint.map(|(z0, z1, tz)| {
            let mut value = 0.;
            for (r, wr) in [(r0, 1. - tr), (r1, tr)] {
                for (y, wy) in [(y0, 1. - ty), (y1, ty)] {
                    let base = (r * RES + y) * RES;
                    value += wr * wy * ((1. - tz) * table[base + z0] + tz * table[base + z1]);
                }
            }
            value
        })
    })
}

#[test]
fn paired_correction_matches_both_single_queries() {
    let angles = [-0.1, 0., 0.00001, 0.4, 0.93, 1., 1.001];
    for color in [[0.; 3], [1.; 3], [0.83, 0.62, 0.21], [0.0001, 0.5, 1.]] {
        for alpha in [0., 0.0001, 0.36, 0.85, 1.] {
            for &i in &angles {
                for &o in &angles {
                    assert_eq!(
                        gains(alpha, [i, o], color),
                        [gain(alpha, i, color), gain(alpha, o, color)]
                    );
                }
            }
        }
    }
}
