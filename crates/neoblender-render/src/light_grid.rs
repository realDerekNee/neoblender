//! Static, bounded-memory world-space proposals for many-light stills.
//! A different light can be important in each cell. Store the entire discrete
//! distribution rather than a single representative, to avoid frozen noise.
//! See bench/core/CONTRACT.md and the estimator in metal_pt.metal.
use crate::pathtracer::{light_local_weight, LightSet, LightShape};
use rayon::prelude::*;

// Large panels tend to fill much of the hemisphere. The point-source
// gloss proxy is useful for isolated local emitters, but can over-focus on
// panel centers. For mixed rigs require at least half the entries to be
// point sources, and enough distinct ones to populate the reservoir.
fn auto_mode(n: usize, points: usize) -> u32 {
    if !(17..=4096).contains(&n) || 2 * points < n || points < 17 {
        0
    } else if points >= 32 {
        0x220
    } else {
        0x208
    }
}

pub(crate) fn mode(ls: &LightSet, enabled: bool) -> u32 {
    let n = ls.sel_pdf.len();
    if !enabled || !(17..=4096).contains(&n) {
        return 0;
    }
    match neoblender_ir::envvar::var("CORE_DI").as_deref() {
        Ok("off") => 0,
        Ok("grid") => 1,
        Ok("ris2") => 2,
        Ok("ris4") => 4,
        Ok("ris8") => 8,
        Ok("guided") => 0x204,
        Ok("guided8") => 0x208,
        Ok("guided16") => 0x210,
        Ok("guided32") => 0x220,
        Ok("guided64") => 0x240,
        Ok("spatial") => 0x102, // Two local candidates plus a neighbouring reservoir.
        _ => auto_mode(
            n,
            ls.analytic
                .iter()
                .filter(|l| matches!(l.shape, LightShape::Point { .. }))
                .count(),
        ),
    }
}

/// Proposal texture variants. This affects the cached buffer, independently
/// of the reservoir size which can be changed without a buffer upload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Distribution {
    Local,
    Soft,
    Fine,
    FineSoft,
    Balanced,
}
impl Distribution {
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    pub(crate) fn configured() -> Self {
        match neoblender_ir::envvar::var("CORE_GRID").as_deref() {
            Ok("soft") => Self::Soft,
            Ok("fine") => Self::Fine,
            Ok("fine_soft") => Self::FineSoft,
            Ok("balanced") => Self::Balanced,
            _ => Self::Local,
        }
    }
}

// Prefix sums rounded to the actual 24-bit uniform variates. A defensive
// component (1/16 global) keeps off-cell lamps, thin spots, and the world
// reachable. Quantize ONCE, recover probabilities by neighbouring differences.
fn row(dst: &mut [f32], ls: &LightSet, p: [f32; 3], kind: Distribution) {
    dst[0] = 0.;
    let mut total = 0f64;
    for (i, v) in dst[1..].iter_mut().enumerate() {
        let mut w = light_local_weight(ls, p, i);
        if matches!(kind, Distribution::Soft | Distribution::FineSoft) {
            w = (w * ls.sel_pdf[i]).sqrt();
        }
        *v = if w.is_finite() && w > 0. { w } else { 0. };
        total += *v as f64;
    }
    // Host PDFs were normalized using f32. Renormalize in f64 before
    // quantization to keep even the last CDF interval strictly positive.
    let mass: f64 = ls.sel_pdf.iter().map(|p| *p as f64).sum();
    let mut prefix = 0f64;
    for (v, &q) in dst[1..].iter_mut().zip(&ls.sel_pdf) {
        let g = q as f64 / mass;
        let local = if total > 0. { *v as f64 / total } else { g };
        prefix += if kind == Distribution::Balanced {
            (local + g) * 0.5
        } else {
            (15. * local + g) / 16.
        };
        *v = ((prefix * 16777216.).round() / 16777216.) as f32;
    }
    *dst.last_mut().unwrap() = 1.;
}

/// Upload layout: lower corner, resolution, xyz scales, reserved, then CDFs.
/// Cap at ~4 MiB (fine mode ~9 MiB), independent of frame size. The fringe covers lights
/// co-planar on a ceiling and points slightly outside their footprint.
pub(crate) fn build(ls: &LightSet, kind: Distribution) -> Vec<f32> {
    let n = ls.sel_pdf.len();
    let fine = matches!(kind, Distribution::Fine | Distribution::FineSoft);
    let (mut dim, max_entries) = if fine { (32usize, 2_300_000) } else { (16, 1_048_576) };
    while dim > 4 && dim.pow(3) * n > max_entries {
        dim /= 2;
    }
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for l in &ls.analytic {
        let center = match l.shape {
            LightShape::Point { p, .. } => p,
            LightShape::Rect { c, .. } => c,
            LightShape::Sun { .. } => continue,
        };
        for i in 0..3 {
            lo[i] = lo[i].min(center[i]);
            hi[i] = hi[i].max(center[i]);
        }
    }
    if !lo[0].is_finite() {
        lo = [-1.; 3];
        hi = [1.; 3];
        dim = 1;
    }
    let pad = (0..3).map(|i| hi[i] - lo[i]).fold(1e-3f32, f32::max) * 0.16;
    let mut size = [0.; 3];
    for i in 0..3 {
        lo[i] -= pad;
        size[i] = (hi[i] + pad - lo[i]) / dim as f32;
    }
    let mut data = vec![0.; 8 + dim.pow(3) * (n + 1)];
    data[..3].copy_from_slice(&lo);
    data[3] = dim as f32;
    data[4..7].copy_from_slice(&size.map(|w| 1. / w));
    data[8..].par_chunks_mut(n + 1).enumerate().for_each(|(id, dst)| {
        let cell = [id % dim, id / dim % dim, id / (dim * dim)];
        let p = std::array::from_fn(|i| lo[i] + (cell[i] as f32 + 0.5) * size[i]);
        row(dst, ls, p, kind);
    });
    data
}

#[cfg(test)]
mod tests {
    // Enumerate both draws, both reservoir choices and the spatial merge.
    // Different cell CDFs, disjoint importance peaks and a light occluded at
    // the source all exercise the need to re-evaluate the target at the receiver.
    #[test]
    fn core_spatial_reservoir_integral() {
        fn enumerate(q: [f64; 3], g: [f64; 3]) -> Vec<(usize, f64, f64)> {
            let mut outcomes = Vec::new();
            for a in 0..3 {
                for b in 0..3 {
                    let total = g[a] / q[a] + g[b] / q[b];
                    for i in [a, b] {
                        let prob = q[a] * q[b] * g[i] / q[i] / total;
                        let weight = total / (2. * g[i]);
                        outcomes.push((i, prob, weight));
                    }
                }
            }
            outcomes
        }
        let target = [0.01, 0.002, 2.];
        let local = enumerate([0.88, 0.02, 0.1], target);
        let neighbor = enumerate([0.002, 0.978, 0.02], [5., 0.001, 0.0001]);
        let f = [0.8, 0., 5.];
        let mut mean = 0.;
        let mut mass = 0.;
        for &(a, pa, wa) in &local {
            for &(b, pb, wb) in &neighbor {
                let sum = target[a] * wa + target[b] * wb;
                for (i, w) in [(a, wa), (b, wb)] {
                    let p = pa * pb * target[i] * w / sum;
                    let weight = 0.5 * sum / target[i];
                    mean += p * weight * f[i];
                    mass += p;
                }
            }
        }
        assert!((mass - 1.).abs() < 1e-12);
        assert!((mean - f.iter().sum::<f64>()).abs() < 1e-12);
    }
}

#[cfg(test)]
mod glass_tests {
    use crate::sampler::Sampler;

    #[test]
    fn core_light_auto_routes() {
        use super::auto_mode;
        for (n, points, mode) in [
            (16, 16, 0),
            (21, 0, 0),
            (78, 31, 0),
            (32, 17, 0x208),
            (66, 65, 0x220),
            (4097, 4097, 0),
        ] {
            assert_eq!(auto_mode(n, points), mode);
        }
    }

    // Conditional diffuse estimator used in metal_pt.metal. The uniform
    // cone is not clipped at the horizon, rejected samples carry zero.
    #[test]
    fn core_glass_guide_preserves_furnace_and_gradient() {
        let count = 1 << 17;
        for (nz, edge) in [(1f64, 0.95f64), (0.5, 0.72), (0.04, 0.68), (0.94, 0.985)] {
            let nx = (1. - nz * nz).sqrt();
            let mut furnace = 0.;
            let mut gradient = 0.;
            let mut in_cone = 0.;
            for i in 0..count {
                let [_, a, b, u] = Sampler::new(42, 8, 23, i).next4().map(f64::from);
                let phi = std::f64::consts::TAU * b;
                let (x, z) = if u < 0.25 {
                    let t = 1. - a * (1. - edge);
                    let r = (1. - t * t).sqrt() * phi.cos();
                    (nx * t + nz * r, nz * t - nx * r)
                } else {
                    (a.sqrt() * phi.cos(), (1. - a).sqrt())
                };
                if z <= 0. {
                    continue;
                }
                let inside = nx * x + nz * z >= edge;
                let q = if inside { 0.5 / (1. - edge) } else { 0. };
                let w = z / (0.75 * z + 0.25 * q);
                assert!(w <= 4. / 3. + 1e-10);
                if inside {
                    in_cone += w;
                }
                furnace += w;
                gradient += w * (1. + 0.35 * x + 0.5 * z);
            }
            let n = count as f64;
            assert!((furnace / n - 1.).abs() < 0.002);
            assert!((gradient / n - 4. / 3.).abs() < 0.002);
            if nz == 1. {
                assert!((in_cone / n - (1. - edge * edge)).abs() < 0.002);
            }
        }
    }
}
