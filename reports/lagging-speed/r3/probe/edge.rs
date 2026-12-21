/// Restore a bounded fraction of measured RGB only across a supported
/// discontinuity. Two standard errors on each side must leave a gap.
/// Use one gain for all channels so the output stays between both estimates.
pub(super) fn edge_detail(w: usize, raw: &[[f32; 3]], variance: &[f32], filtered: &mut [[f32; 3]]) {
    use rayon::prelude::*;
    assert!(w > 0 && raw.len() == filtered.len() && raw.len() == variance.len() && raw.len() % w == 0);
    let h = raw.len() / w;
    let lum = |p: &[f32; 3]| 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
    let measurement: Vec<_> = raw.iter().zip(variance).map(|(p, v)| [lum(p), v.sqrt()]).collect();
    filtered.par_iter_mut().enumerate().for_each(|(i, dst)| {
        let [y, se] = measurement[i];
        let diff = y - lum(dst);
        if !diff.is_finite() || !se.is_finite() || y <= 4. * se || diff * diff <= 2. * variance[i] {
            return;
        }
        let (col, row) = (i % w, i / w);
        let (mut hi, mut lo) = (0.0_f32, f32::INFINITY);
        for py in row.saturating_sub(1)..=(row + 1).min(h - 1) {
            for px in col.saturating_sub(1)..=(col + 1).min(w - 1) {
                let [m, s] = measurement[py * w + px];
                if m.is_finite() && s.is_finite() && m >= 0. {
                    hi = hi.max(m - 2. * s);
                    lo = lo.min(m + 2. * s);
                }
            }
        }
        if hi <= 0. || y <= 0.1 * hi || lo >= 0.6 * hi {
            return;
        }
        let support = ((0.6 * hi - lo) / (0.4 * hi)).min(1.);
        let gain = support * (1. - 2. * variance[i] / (diff * diff));
        if gain.is_finite() && gain > 0. {
            for (channel, measured) in dst.iter_mut().zip(raw[i]) {
                *channel += gain * (measured - *channel);
            }
        }
    });
}

#[test]
fn glass_edges_require_local_contrast_and_precision() {
    let raw = [[0.01; 3], [0.5; 3], [1.; 3], [2.; 3]];
    let mut filtered = [[0.1; 3], [0.8; 3], [0.5; 3], [1.; 3]];
    let original = filtered;
    edge_detail(2, &raw, &[0., 0.0004, 0.125, f32::NAN], &mut filtered);
    // Too dark, supported edge, noisy, invalid.
    assert_eq!(filtered[0], original[0]);
    assert!(filtered[1][0] > raw[1][0] && filtered[1][0] < original[1][0]);
    assert_eq!(filtered[2..], original[2..]);

    let mut flat = [[0.25; 3]; 4];
    edge_detail(1, &[[0.8; 3]; 4], &[0.; 4], &mut flat);
    assert_eq!(flat, [[0.25; 3]; 4]);
    let mut singleton = [[0.5; 3]];
    edge_detail(1, &[[1.; 3]], &[0.], &mut singleton);
    assert_eq!(singleton, [[0.5; 3]]);
}

#[test]
fn edge_recovery_stays_on_the_same_rgb_segment() {
    let raw = [[0.001; 3], [1., 2., 3.]];
    let mut filtered = [[0.1; 3], [3., 1., 0.]];
    edge_detail(2, &raw, &[0., 0.01], &mut filtered);
    let [r, g, b] = filtered[1];
    let gain = (3. - r) * 0.5;
    assert!(gain > 0. && gain <= 1.);
    assert!((g - 1. - gain).abs() < 1e-5);
    assert!((b - 3. * gain).abs() < 1e-5);
}
