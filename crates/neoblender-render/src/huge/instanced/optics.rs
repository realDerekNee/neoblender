//! A private secondary-ray stack is valid for plain surface transport.
//! Transparent layers, media and extra film passes need state it does not
//! carry. Require proof from the actual, validated sockets after edits.
use super::{guides::PathStats, Value};
use rayon::prelude::*;

mod profile;

pub(super) fn ideal_dielectric(materials: &[Value]) -> bool {
    // The speed-line reserve tagged glossy paths below roughness 0.1.
    // Here the transmitter must additionally be a delta BSDF. No extra
    // batch or stopping criterion is attached to either classification.
    let mut glass = false;
    for m in materials {
        let graph = &m["node_graph"];
        let (Some(ops), Some(leaves)) = (graph["ops"].as_array(), graph["leaves"].as_array()) else {
            return false;
        };
        if m.get("medium_index").is_some()
            || graph["version"] != 2
            || leaves.len() != 1
            || leaves[0][0] != 0
            || ops.iter().any(|op| op[0] != "constant")
        {
            return false;
        }
        let socket = |k: usize| {
            let index = leaves[0][2][k].as_u64()? as usize;
            ops.get(index)?[3][0][0].as_f64()
        };
        // Full coverage and no subsurface, emission, coat, sheen or thin wall.
        if socket(7) != Some(1.) || [8, 13, 21, 24, 27].iter().any(|&k| socket(k) != Some(0.)) {
            return false;
        }
        glass |= socket(0) == Some(1.)
            && socket(3) == Some(0.)
            && socket(4).is_some_and(|v| v > 1.)
            && socket(5) == Some(0.)
            && socket(6) == Some(1.);
    }
    glass
}

type Rgb = [f32; 3];
fn mean(c: Rgb) -> f32 {
    (c[0] + c[1] + c[2]) / 3.
}
fn mix(a: Rgb, b: Rgb, t: f32) -> Rgb {
    std::array::from_fn(|k| a[k] + t * (b[k] - a[k]))
}

/// Work exclusively on a snapshot of the current live film. All evidence
/// is per camera path (including its secondary tree), never per child ray.
pub(super) fn reconstruct(
    w: usize,
    radius: f32,
    raw: &[Rgb],
    rgb: &mut [Rgb],
    stats: &[PathStats],
) -> Result<(), String> {
    if w == 0 || raw.is_empty() || raw.len() % w != 0 || raw.len() != rgb.len() || raw.len() != stats.len() {
        return Err("invalid optical film".into());
    }
    let variance: Vec<_> = stats.iter().map(|s| s.variance).collect();
    if !variance.iter().all(|&v| v.is_finite() && v >= 0.) {
        return Err("invalid optical variance".into());
    }
    crate::metal_still::edge_detail(w, raw, &variance, rgb);
    crate::metal_still::reduce_ringing(w, raw, &variance, rgb);
    crate::metal_still::glass_residuals(w, raw, &variance, rgb, true, true);
    recover(w, radius, raw, rgb, &variance);
    Ok(())
}

// Regress the measured residual on a high-pass component of the filtered
// film. Unitless terms make exposure cancel. Only correct in the direction
// supported by this pixel, bounded by its unfiltered radiance.
#[derive(Clone, Copy, Default)]
struct Evidence {
    contrast: f32,
    band: f32,
    dot: f32,
    energy: f32,
    noise: f32,
    variance: f32,
}
fn recover(w: usize, radius: f32, raw: &[Rgb], rgb: &mut [Rgb], variance: &[f32]) {
    let h = raw.len() / w;
    if w < 3 || h < 3 {
        return;
    }
    let level: Vec<_> = raw.iter().map(|&c| mean(c).max(0.)).collect();
    let power = (level.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>() / level.len() as f64) as f32;
    if power <= 0. || !power.is_finite() {
        return;
    }
    let threshold = power * 0.36;
    let luma: Vec<_> = rgb.iter().map(|&c| mean(c).max(0.)).collect();
    let neighbors = |i: usize, r: usize| {
        let (x, y) = (i % w, i / w);
        (y.saturating_sub(r)..=(y + r).min(h - 1))
            .flat_map(move |j| j * w + x.saturating_sub(r)..=j * w + (x + r).min(w - 1))
    };
    let field: Vec<_> = (0..raw.len())
        .into_par_iter()
        .map(|i| {
            let value = luma[i];
            let (mut hi, mut lo, mut total, mut n) = (value, value, 0., 0.);
            for j in neighbors(i, 1) {
                hi = hi.max(luma[j]);
                lo = lo.min(luma[j]);
                total += luma[j];
                n += 1.;
            }
            if hi <= 0. {
                return Evidence::default();
            }
            let band = value - (total - value) / (n - 1.);
            let basis = band / hi;
            let noise = variance[i] / (hi * hi).max(f32::MIN_POSITIVE);
            Evidence {
                contrast: hi - lo,
                band,
                dot: ((level[i] - value) / hi) * basis,
                energy: basis * basis,
                noise: noise * basis * basis,
                variance: noise,
            }
        })
        .collect();
    rgb.par_iter_mut().enumerate().for_each(|(i, c)| {
        let a = field[i];
        let v = luma[i];
        if v <= 0. || a.contrast <= 0. {
            return;
        }
        let mut dot = 0.;
        let mut norm = 0.;
        let mut error = 0.;
        for j in neighbors(i, 4) {
            let p = field[j];
            dot += p.dot;
            norm += p.energy + p.variance / 16.;
            error += p.noise;
        }
        let gain = ((dot - error.sqrt()) / norm.max(f32::MIN_POSITIVE)).clamp(0., 1.);
        let delta = level[i] - v;
        let supported = (gain * a.band).clamp(delta.min(0.), delta.max(0.));
        let adjusted = c.map(|x| x * (1. + supported / v));
        // Preserve the low-variance HDR shoulder that the network compresses.
        let depth = v.max(level[i] - 2. * variance[i].sqrt());
        let bright = depth * depth / (depth * depth + threshold);
        let edge = a.contrast * a.contrast;
        let reliable = edge / (edge + 2. * variance[i]).max(f32::MIN_POSITIVE);
        *c = mix(adjusted, raw[i], bright * reliable);
    });
    profile::fit(w, radius, raw, &level, rgb, variance);
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    fn material() -> Value {
        let mut sockets = [0u32; 28];
        for i in [0, 6, 7] {
            sockets[i] = 1;
        }
        sockets[4] = 2;
        json!({"node_graph":{"version":2,"ops":[["constant",0,[],[[0.]]],["constant",0,[],[[1.]]],["constant",0,[],[[1.5]]]],"leaves":[[0,1,sockets]]}})
    }
    #[test]
    fn require_a_proven_smooth_transmitter_and_plain_neighbors() {
        let a = material();
        assert!(ideal_dielectric(std::slice::from_ref(&a)));
        for i in [0, 3, 4, 5, 6, 7, 8, 13, 21, 24, 27] {
            let mut other = a.clone();
            other["node_graph"]["leaves"][0][2][i] = json!(if [0, 4, 6, 7].contains(&i) { 0 } else { 1 });
            assert!(!ideal_dielectric(std::slice::from_ref(&other)));
            assert_eq!(ideal_dielectric(&[a.clone(), other]), matches!(i, 0 | 3 | 4 | 5 | 6));
        }
        for mut other in [json!({}), material()] {
            other["medium_index"] = json!(1);
            assert!(!ideal_dielectric(&[a.clone(), other]));
        }
        let mut other = a.clone();
        other["node_graph"]["ops"][0][0] = json!("image");
        assert!(!ideal_dielectric(&[a, other]));
    }
    #[test]
    fn split_before_clipping_matches_the_discrete_estimator() {
        let clip = |v: f32, limit: f32| if limit > 0. { v.min(limit) } else { v };
        for probability in [0.001, 0.04, 0.5, 0.99] {
            for survival in [0.1, 1.] {
                let mass = probability * survival;
                for incoming in [0.1, 4., 100.] {
                    for limit in [0., 1., 10.] {
                        let expected = mass * clip(incoming / mass, limit);
                        assert!((clip(incoming, mass * limit) - expected).abs() < 2.0e-5);
                    }
                }
            }
        }
    }
}
