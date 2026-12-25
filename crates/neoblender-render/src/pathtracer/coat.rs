//! Energy trapped between the coat and the opaque specular substrate.
//!
//! For unit coat weight, integrating min(Ti, To) * f_spec rather than
//! Ti * f_spec leaves L(i) = integral f_spec(i,o) [Rc(o)-Rc(i)]+ dA(o)
//! available to the substrate. Here dA(o) = cos(theta_o) d omega_o.
//! The bracket scales linearly with coat weight. Return these paths to
//! the diffuse substrate rather than treating them as absorbed by a
//! colorless coat. This is a diffuse redistribution approximation.

use super::{
    fresnel_dielectric, fresnel_dielectric_fss, ggx_lambda, layer_reflection, multi_tint, sample_vndf, COAT_IOR,
};
use crate::microfacet::{lerp_idx, radical_inverse2, sample_glass_table, tables, RES};
use rayon::prelude::*;
use std::sync::OnceLock;

const SLICE: usize = RES * RES * RES;

fn axis(i: usize) -> f32 {
    (i as f32 / (RES - 1) as f32).powi(2)
}

// One row per substrate roughness and incident cosine. Share each VNDF
// direction across all indices of refraction and all coat roughnesses.
fn blocked_row(i: usize) -> [[f32; RES]; RES] {
    let mut row = [[0.; RES]; RES];
    let a = axis(i / RES);
    if a == 0. {
        return row; // delta mirror, To = Ti
    }
    let mu = axis(i % RES).max(1e-4);
    let wi = [(1. - mu * mu).sqrt(), 0., mu];
    let li = ggx_lambda(mu, a * a);
    let eta: [f32; RES] = std::array::from_fn(|z| {
        let q = axis(z).min(0.9999);
        (1. + q) / (1. - q)
    });
    let rc: [f32; RES] = std::array::from_fn(|c| layer_reflection(axis(c), mu, COAT_IOR));
    const N: u32 = 512;
    for k in 0..N {
        let h = sample_vndf(wi, a, (k as f32 + 0.5) / N as f32, radical_inverse2(k));
        let ci = wi[0] * h[0] + wi[2] * h[2];
        let out = 2. * ci * h[2] - mu;
        if ci <= 0. || out <= 0. {
            continue;
        }
        let g = (1. + li) / (1. + li + ggx_lambda(out, a * a));
        let f = eta.map(|e| fresnel_dielectric(ci, e).0 * g);
        for c in 0..RES {
            let blocked = layer_reflection(axis(c), out, COAT_IOR) - rc[c];
            if blocked > 0. {
                for z in 1..RES {
                    row[c][z] += blocked * f[z];
                }
            }
        }
    }
    // The separable GGX multiple-scatter term is attenuated too.
    let (e, ea) = tables().e(a, mu);
    for c in 0..RES {
        let mut ms = 0.;
        if ea < 1. {
            for k in 0..64 {
                let out = ((k as f32 + 0.5) / 64.).sqrt();
                let blocked = (layer_reflection(axis(c), out, COAT_IOR) - rc[c]).max(0.);
                ms += blocked * (1. - tables().e(a, out).0);
            }
            ms *= (1. - e) / ((1. - ea) * 64.);
        }
        for z in 1..RES {
            row[c][z] = row[c][z] / N as f32 + ms * multi_tint(fresnel_dielectric_fss(eta[z]), ea);
        }
    }
    row
}

/// Packed as L[coat][roughness][sqrt(mu)][ior] then mean L[coat][roughness][ior].
/// Independent of the product cache. Metal consumes the same float buffer.
#[inline]
pub(crate) fn data() -> &'static [f32] {
    static DATA: OnceLock<Vec<f32>> = OnceLock::new();
    crate::lazy_table::cached_floats(&DATA, "coat", (RES + 1) * SLICE, || {
        let rows: Vec<_> = (0..RES * RES).into_par_iter().map(blocked_row).collect();
        let mut values = Vec::with_capacity((RES + 1) * SLICE);
        for c in 0..RES {
            for row in &rows {
                values.extend_from_slice(&row[c]);
            }
        }
        // Same projected-solid-angle quadrature as exit_layer. The sum
        // commutes with linear interpolation in the material parameters.
        for c in 0..RES {
            for r in 0..RES {
                for z in 0..RES {
                    let mut mean = 0.;
                    for i in 0..16 {
                        let mu = ((i as f32 + 0.5) / 16.).sqrt();
                        let (y, j, f) = lerp_idx(mu.sqrt());
                        mean += rows[r * RES + y][c][z] * (1. - f) + rows[r * RES + j][c][z] * f;
                    }
                    values.push(mean / 16.);
                }
            }
        }
        values
    })
}

pub(super) fn loss(alpha: f32, mu: f32, eta: f32, coat_alpha: f32) -> (f32, f32) {
    if eta < 1. {
        return (0., 0.); // external-interface LUT only
    }
    let tab = data();
    let (c0, c1, w) = lerp_idx(coat_alpha.sqrt());
    // Same 3-D coordinates and 2-D means as the glass tables.
    let sample = |c| {
        let mean = RES * SLICE + c * RES * RES;
        sample_glass_table(alpha, mu, eta, &tab[c * SLICE..], &tab[mean..])
    };
    let a = sample(c0);
    let b = sample(c1);
    (a.0 * (1. - w) + b.0 * w, a.1 * (1. - w) + b.1 * w)
}
