//! Fit only persistent, one-dimensional profiles. The filter is the
//! project's separable Blackman-Harris footprint. At a step we can infer
//! the edge phase from coverage, instead of sharpening the display RGB.
//! An isolated filament has two edges. Pool its raw measurements along
//! the filament only, without moving colour across it.
use super::{mean, mix, Rgb};
use rayon::prelude::*;
use std::f32::consts::PI;

fn coverage(distance: f32, radius: f32) -> f32 {
    let t = (distance / radius).clamp(-1., 1.);
    let (s, c) = (PI * t).sin_cos();
    let shape = 0.48829 + 0.14128 * c + 0.01168 / 3. * (4. * c * c - 1.);
    (0.5 + 0.5 * t + s * shape / (0.35875 * 2. * PI)).clamp(0., 1.)
}

fn phase(p: f32, radius: f32) -> f32 {
    let table = crate::pathtracer::filter_table();
    let x = (p * table.len() as f32 - 0.5).clamp(0., (table.len() - 1) as f32);
    let a = (x as usize).min(table.len() - 2);
    (table[a] + (x - a as f32) * (table[a + 1] - table[a])) * (radius / 1.5)
}

struct Film<'a> {
    raw: &'a [Rgb],
    level: &'a [f32],
    variance: &'a [f32],
    luminance: &'a [f32],
    radius: f32,
}

// Validate one transverse cut. Flat plateaus on both sides and a low
// reprojection error rule out corners, intersecting lines and texture.
fn cut(get: impl Fn(isize) -> f32, high: f32, radius: f32, tolerance: f32) -> Option<(f32, f32)> {
    let (lo, hi) = (get(-3), get(3));
    if lo >= 0.15 * high
        || (hi - high).abs() >= 0.065 * high
        || (get(4) - hi).abs() >= 0.03 * high
        || (get(-4) - lo).abs() >= 0.02 * high
        || get(1) < get(0) - 0.05 * high
        || get(0) < get(-1) - 0.05 * high
    {
        return None;
    }
    let p: [f32; 5] = std::array::from_fn(|k| ((get(k as isize - 2) - lo) / (hi - lo)).clamp(0., 1.));
    let (mut wt, mut sum) = (0., 0.);
    for (k, &v) in p.iter().enumerate() {
        let w = v * (1. - v);
        sum += w * (phase(v, radius) + 2. - k as f32);
        wt += w;
    }
    let d = if wt > 0.001 {
        sum / wt
    } else {
        p.iter().sum::<f32>() - 2.5
    };
    if d.abs() >= 2.1
        || p.iter()
            .enumerate()
            .any(|(k, &v)| (coverage(d + k as f32 - 2., radius) - v).abs() >= tolerance)
    {
        return None;
    }
    Some((d, wt + 0.02))
}

impl Film<'_> {
    // The caller checks both margins before constructing the two strides.
    fn step(&self, i: usize, across: isize, along: isize, filtered: Rgb) -> Option<Rgb> {
        let f = self.luminance;
        let v = if f[i.wrapping_add_signed(across)] > f[i.wrapping_add_signed(-across)] {
            across
        } else {
            -across
        };
        let at = |x: isize| i.wrapping_add_signed(v * x);
        let high = f[at(3)];
        if high <= 0.
            || (high - f[at(4)]).abs() >= 0.1 * high
            || f[at(2)] - f[at(-2)] <= 0.35 * high
            || f[at(-3)].max(f[at(-4)]) >= 0.15 * high
            || self.level[at(-3)] * 16. >= high
        {
            return None;
        }
        for (side, tol) in [(1, 0.015), (-1, 0.01)] {
            let (a, b) = (at(3 * side), at(4 * side));
            if self.variance[a].sqrt() + self.variance[b].sqrt() >= tol * high
                || (self.level[a] - self.level[b]).abs() >= 2. * tol * high
            {
                return None;
            }
        }
        // A short run must be a precise fit. At a high-contrast edge
        // a small camera pilot can lie entirely on one side. Accept
        // that uncertainty only with independent support on both sides
        // along the tangent, across almost the entire 13-cut span.
        if self.level[at(-3)] * 32. < high {
            if let Some(out) = self.fit_step(i, v, along, filtered, high, true) {
                return Some(out);
            }
        }
        self.fit_step(i, v, along, filtered, high, false)
    }

    fn fit_step(&self, i: usize, v: isize, along: isize, filtered: Rgb, high: f32, extended: bool) -> Option<Rgb> {
        const R: isize = 6;
        let at = |x: isize| i.wrapping_add_signed(v * x);
        let (minimum, tolerance, phase_limit, rms) = if extended {
            (2 * R, 0.22, 0.25, 0.125)
        } else {
            (R, 0.16, 0.16, 0.06)
        };
        let mut center = None;
        let (mut n, mut s, mut x, mut y, mut xx, mut xy, mut yy) = (0, 0., 0., 0., 0., 0., 0.);
        for t in -R..=R {
            let get = |k| self.level[at(k).wrapping_add_signed(t * along)];
            if let Some((d, w)) = cut(get, high, self.radius, tolerance) {
                if t == 0 {
                    center = Some(d);
                }
                let u = t as f32;
                n += 1;
                s += w;
                x += w * u;
                y += w * d;
                xx += w * u * u;
                xy += w * u * d;
                yy += w * d * d;
            }
        }
        let middle = center?;
        if n < minimum || x.abs() > s * R as f32 * 0.55 {
            return None;
        }
        let slope = (xy - x * y / s) / (xx - x * x / s);
        let shift = (y - x * slope) / s;
        let err = (yy - shift * y - slope * xy) / s;
        if slope.abs() >= 0.25 || shift.abs() >= 1.45 || (shift - middle).abs() >= phase_limit || err >= rms * rms {
            return None;
        }
        let p = coverage(shift / (1. + slope * slope).sqrt(), self.radius);
        let reconstructed = mix(self.raw[at(-3)], self.raw[at(3)], p);
        if (mean(reconstructed) - self.luminance[i]).abs() >= 0.17 * high {
            return None;
        }
        // The bright plateau is already well measured.
        let confidence = ((0.95 - p) * 2.).clamp(0., 1.);
        Some(mix(filtered, reconstructed, confidence))
    }

    fn filament(&self, i: usize, across: isize, along: isize) -> Option<Rgb> {
        const R: isize = 15;
        let f = self.luminance;
        let get = |t: isize, k: isize| f[i.wrapping_add_signed(t * along + k * across)];
        let side = |t| get(t, -3) + get(t, 3) + get(t, -4) + get(t, 4);
        let peak = |t| get(t, -1) + get(t, 0) + get(t, 1);
        let high = get(0, -1).max(f[i]).max(get(0, 1));
        if f[i] <= 0.05 * high || side(0) > 0.25 * high || high <= 0.5 * get(0, -2).max(get(0, 2)) {
            return None;
        }
        let a: f32 = (-R..0).map(peak).sum();
        let b: f32 = (1..=R).map(peak).sum();
        let flux = (a + b + peak(0)) / (2 * R + 1) as f32;
        if (a - b).abs() >= 0.65 * flux * R as f32 || (peak(0) - flux).abs() >= 0.85 * flux {
            return None;
        }
        let mut support = 0;
        let (mut sum, mut total) = ([0.; 3], 0.);
        for t in -R..=R {
            let p = peak(t);
            if p <= 0.1 * flux || p >= 3. * flux || side(t) >= 0.125 * p || get(t, 0) <= 0.01 * p {
                continue;
            }
            let w = 1. - (t as f32 / (R + 1) as f32).powi(2);
            let rgb = self.raw[i.wrapping_add_signed(t * along)];
            for k in 0..3 {
                sum[k] += w * rgb[k];
            }
            total += w;
            support += 1;
        }
        // Support on both sides, including a measured centre. Reject
        // isolated hot samples in the raw data instead of spreading them.
        if support < 27 || total <= 0. || mean(sum) > 2. * flux * total {
            return None;
        }
        Some(sum.map(|v| v / total))
    }
}

// At a cluster of glints the column beside a bright line can be a
// *different* line. Compare a five-pixel transverse profile at each
// distance along the tangent. Only radiance on the same line is pooled.
// Work in sqrt intensity for shape comparisons, linear RGB for the fit.
fn ridge(f: &[f32], i: usize, across: isize) -> Option<f32> {
    let at = |k: isize| f[i.wrapping_add_signed(k * across)];
    let high = (-2..=2).map(at).fold(0., f32::max);
    if f[i] <= 0.06 * high || (-4..=4).any(|t| 0.7 * at(t) > high) {
        return None;
    }
    let floor = |dir: isize| (1isize..=6).map(|k| at(k * dir)).fold(high, f32::min);
    let saddle = floor(-1).max(floor(1));
    if saddle >= (0.4 * high).min(0.75 * f[i]) || !(-2..=2).any(|k| at(k) * 3. < high) {
        return None;
    }
    Some(high)
}

fn gather_ridge(f: &[f32], raw: &[Rgb], i: usize, across: isize, along: isize) -> Option<(f32, Rgb)> {
    const SPAN: isize = 16;
    let high = ridge(f, i, across)?;
    let mut sides = [0.; 2];
    let mut matched = [0; 2];
    let (mut energy, mut weight, mut strong, mut support) = (0., 0., 0_f32, 0);
    let mut rgb = [0.; 3];
    for t in -SPAN..=SPAN {
        let j = i.wrapping_add_signed(t * along);
        if ridge(f, j, across).is_some() {
            support += 1;
            if t != 0 {
                matched[usize::from(t > 0)] += 1;
            }
        }
        let mut diff = 0.;
        for k in -2..=2 {
            let a = f[i.wrapping_add_signed(k * across)];
            let b = f[j.wrapping_add_signed(k * across)];
            diff += (a - b) * (a - b);
        }
        let shape = 1. + diff / (5. * 0.25 * 0.25 * high * high).max(f32::MIN_POSITIVE);
        let w = (1. - (t as f32 / (SPAN + 1) as f32).powi(2)) / (shape * shape);
        if t != 0 {
            sides[usize::from(t > 0)] += w;
        }
        for c in 0..3 {
            rgb[c] += w * raw[j][c];
        }
        strong = strong.max(w * mean(raw[j]));
        weight += w;
        energy += w * w;
    }
    // No single sample may explain the line. Require matching cross
    // sections on both sides and at least six effective observations.
    let count = weight * weight / energy;
    if matched[0].min(matched[1]) < 4
        || support < 9
        || count <= 6.
        || strong * 2. >= mean(rgb)
        || sides[0].min(sides[1]) < weight * 0.08
    {
        return None;
    }
    let confidence = ((count - 6.) / 6.).clamp(0., 1.)
        * ((support as f32 / (2 * SPAN + 1) as f32 - 0.25) * 3.).clamp(0., 1.)
        * (5. * sides[0].min(sides[1]) / weight).min(1.);
    Some((confidence, rgb.map(|v| v / weight)))
}

fn clusters(w: usize, h: usize, raw: &[Rgb], rgb: &mut [Rgb]) {
    let signal = rgb.iter().map(|&v| mean(v).max(0.).sqrt()).collect::<Vec<_>>();
    rgb.par_iter_mut().enumerate().for_each(|(i, c)| {
        if signal[i] == 0. {
            return;
        }
        let x = (i % w).min(w - 1 - i % w);
        let y = (i / w).min(h - 1 - i / w);
        let mut best = (0., *c);
        for (a, b, across, along) in [(x, y, 1, w), (y, x, w, 1)] {
            if a >= 6 && b >= 16 {
                if let Some(trial) = gather_ridge(&signal, raw, i, across as isize, along as isize) {
                    if trial.0 > best.0 {
                        best = trial;
                    }
                }
            }
        }
        *c = mix(*c, best.1, best.0);
    });
}

pub(super) fn fit(w: usize, radius: f32, raw: &[Rgb], level: &[f32], rgb: &mut [Rgb], variance: &[f32]) {
    let h = raw.len() / w;
    if w < 9 || h < 9 || !(0.5..=2.).contains(&radius) {
        return;
    }
    let luminance = rgb.iter().map(|&p| mean(p).max(0.)).collect::<Vec<_>>();
    let film = Film {
        raw,
        level,
        variance,
        luminance: &luminance,
        radius,
    };
    rgb.par_iter_mut().enumerate().for_each(|(i, c)| {
        if luminance[i] <= 0. {
            return;
        }
        let x = (i % w).min(w - 1 - i % w);
        let y = (i / w).min(h - 1 - i / w);
        for (a, b, across, along) in [(y, x, w, 1), (x, y, 1, w)] {
            if a < 4 || b < 6 {
                continue;
            }
            if let Some(out) = film.step(i, across as isize, along as isize, *c) {
                *c = out;
                return;
            }
            if b >= 15 {
                if let Some(out) = film.filament(i, across as isize, along as isize) {
                    *c = out;
                    return;
                }
            }
        }
    });
    clusters(w, h, raw, rgb);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filter_matches_the_camera_table_at_multiple_radii() {
        for radius in [0.75, 1., 1.5, 2.] {
            for i in 1..100 {
                let probability = i as f32 / 100.;
                let actual = coverage(phase(probability, radius), radius);
                assert!((actual - probability).abs() < 0.0001);
            }
            let good = |x: isize| 0.01 + 0.99 * coverage(x as f32 - 0.25, radius);
            let (d, _) = cut(good, 1., radius, 0.16).unwrap();
            assert!((d + 0.25).abs() < 0.002);
            assert!(cut(|x| if x == -1 { 0.98 } else { good(x) }, 1., radius, 0.22).is_none());
            assert!(cut(|x| if x == 4 { 0.55 } else { good(x) }, 1., radius, 0.22).is_none());
        }
    }

    #[test]
    fn a_missed_pixel_needs_consistent_cuts_on_both_sides() {
        let w: usize = 17;
        let i = w * 8 + 8;
        let mut signal: Vec<_> = (0..w * w)
            .map(|j| {
                let phase = if j % w == 8 { -0.58 } else { -0.37 };
                0.01 + 0.99 * coverage((j / w) as f32 - 8. + phase, 1.5)
            })
            .collect();
        let estimate = |profile: &[f32]| {
            let samples = profile.iter().map(|&s| [s; 3]).collect::<Vec<_>>();
            let f = Film {
                raw: &samples,
                level: profile,
                variance: &vec![0.; w * w],
                luminance: profile,
                radius: 1.5,
            };
            f.step(i, w as isize, 1, samples[i])
        };
        assert!(estimate(&signal).unwrap()[0] > signal[i] + 0.05);
        // A short patch may be a corner. Insufficient coverage gives no fit.
        for col in 0..6 {
            signal[i + 3 * w - 8 + col] = 0.;
        }
        assert!(estimate(&signal).is_none());
    }

    #[test]
    fn a_continuous_line_uses_only_its_own_tangent() {
        let (w, h) = (17, 41);
        let n = w * h;
        let i = w * (h / 2) + w / 2;
        for vertical in [true, false] {
            let (width, along) = if vertical { (w, w) } else { (h, 1) };
            let index = if vertical { i } else { (w / 2) * h + h / 2 };
            let mut raw = vec![[0.; 3]; n];
            let mut filtered = raw.clone();
            for j in -20isize..=20 {
                let k = index.wrapping_add_signed(j * along as isize);
                raw[k] = [1., 0.5, 0.25];
                filtered[k] = raw[k];
            }
            raw[index] = [0.; 3];
            filtered[index] = [0.4, 0.2, 0.1];
            let lum = raw.iter().copied().map(mean).collect::<Vec<_>>();
            let mut gap = filtered.clone();
            fit(width, 1.5, &raw, &lum, &mut filtered, &vec![0.1; n]);
            assert!(filtered[index][0] > 0.8);
            assert!((filtered[index][1] * 2. - filtered[index][0]).abs() < 1e-6);
            assert_eq!(filtered[index + if vertical { 1 } else { h }], [0.; 3]);
            for t in 1..=15 {
                gap[index + t * along] = [0.; 3];
            }
            fit(width, 1.5, &raw, &lum, &mut gap, &vec![0.1; n]);
            assert_eq!(gap[index], [0.4, 0.2, 0.1]);
        }
    }

    #[test]
    fn a_bright_neighbor_cannot_paint_the_adjacent_ridge() {
        let w = 41;
        let i = w * 20 + 20;
        let mut raw = vec![[0.; 3]; w * w];
        for row in 0..w {
            raw[row * w + 20] = [0.8, 0., 0.];
            raw[row * w + 23] = [0., 1., 0.];
        }
        let f = raw.iter().map(|&v| mean(v).sqrt()).collect::<Vec<_>>();
        raw[i] = [0.; 3];
        let (confidence, c) = gather_ridge(&f, &raw, i, 1, w as isize).unwrap();
        assert!(confidence > 0.99 && c[0] > 0.7 && c[1] == 0.);
        raw[i + w] = [1000.; 3];
        assert!(gather_ridge(&f, &raw, i, 1, w as isize).is_none());
        assert!(gather_ridge(&f, &raw, i, w as isize, 1).is_none());
    }

    #[test]
    fn reject_flat_background_and_unsupported_filter_width() {
        let n = 39 * 39;
        let raw = vec![[1.; 3]; n];
        for radius in [0., 1.5, 3.] {
            let mut v = vec![[0.8; 3]; n];
            fit(39, radius, &raw, &vec![1.; n], &mut v, &vec![0.; n]);
            assert_eq!(v, vec![[0.8; 3]; n]);
        }
    }
}
