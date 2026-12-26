//! Preserve guide-supported colour and microcontrast in a denoised still.
//! Everything here is linear. Only the current render's raw colour, diffuse
//! albedo and quality-filter result are inputs.
use rayon::prelude::*;

type Rgb = [f32; 3];

#[inline]
fn intensity(v: Rgb) -> f32 {
    (v[0] + v[1] + v[2]) * (1.0 / 3.0)
}

#[inline]
fn norm(v: Rgb) -> f32 {
    v[0].abs().max(v[1].abs()).max(v[2].abs())
}

#[inline]
fn hue(v: Rgb, y: f32) -> Rgb {
    let inv = 1.0 / y.max(1e-6);
    v.map(|x| x * inv)
}

#[inline]
fn difference(a: Rgb, b: Rgb) -> Rgb {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

// Raw chromaticity can be much less noisy than raw brightness. Estimate
// the light's residual tint relative to the guide, retaining even a weak
// colour cast. Fall back to the filter under coloured light or reflections.
#[inline]
fn sample(raw: Rgb, guide: Rgb, g: f32) -> (Rgb, f32) {
    let y = intensity(raw);
    if !(y > 1e-6 && g > 1e-6 && y.is_finite() && g.is_finite()) {
        return ([0.; 3], 0.);
    }
    let tint = difference(hue(raw, y), hue(guide, g));
    (tint, (2.0 - 100.0 * norm(tint)).clamp(0., 1.))
}

#[derive(Clone, Copy)]
struct Feature {
    g: f32,
    y: f32,
    tint: Rgb,
    support: f32,
}

#[inline]
fn recover(i: usize, w: usize, guide: Rgb, original: Rgb, features: &[Feature]) -> Rgb {
    let Feature { y, g, support, .. } = features[i];
    if !(support > 0. && y > 1e-6 && y.is_finite()) {
        return original;
    }
    let base = hue(guide, g);
    let trust = support * (2. - 16. * norm(difference(hue(original, y), base))).clamp(0., 1.);
    if trust == 0. {
        return original;
    }
    let mut sum = [0.; 3];
    let mut weight = 0.;
    let (mut lo, mut hi, mut gs, mut ys) = (g, g, 0., 0.);
    for row in [i - w, i, i + w] {
        for p in &features[row - 1..=row + 1] {
            for k in 0..3 {
                sum[k] += p.tint[k];
            }
            weight += p.support;
            gs += p.g;
            ys += p.y;
            lo = lo.min(p.g);
            hi = hi.max(p.g);
        }
    }
    if weight < 3. || gs <= 0. || ys <= 0. {
        return original;
    }
    // Give back at most 5% of the smaller signed contrast shared by
    // the guide and the filter. Reject silhouette steps and cap gain
    // to 1.25% even if a single pixel dominates the footprint.
    let dg = 9. * g / gs - 1.;
    let dy = 9. * y / ys - 1.;
    let agreement = if dg * dy > 0. {
        dg.abs().min(dy.abs()).min(0.25).copysign(dg)
    } else {
        0.
    };
    let texture = (1.5 - 2. * (hi - lo) / g).clamp(0., 1.);
    let target = y * (1. + 0.05 * texture * agreement);
    let mut out = original;
    for k in 0..3 {
        let p = target * (base[k] + sum[k] / weight);
        if !(p >= 0. && p.is_finite()) {
            return original;
        }
        out[k] += trust * (p - original[k]);
    }
    out
}

pub(super) fn apply(w: usize, raw: &[Rgb], guide: &[Rgb], filtered: &mut [Rgb]) {
    if w < 3
        || filtered.len() / w < 3
        || filtered.len() % w != 0
        || guide.len() != filtered.len()
        || raw.len() != filtered.len()
    {
        return;
    }
    // Cross-row reads only need the original intensity. Every worker
    // builds its own one-row halo from immutable inputs. No history.
    let light: Vec<_> = filtered.iter().copied().map(intensity).collect();
    let end = filtered.len() - w;
    let band = 24 * w;
    filtered[w..end]
        .par_chunks_mut(band)
        .enumerate()
        .for_each_init(Vec::new, |features, (block, pixels)| {
            let start = block * band;
            features.clear();
            features.extend((start..start + pixels.len() + 2 * w).map(|i| {
                let g = intensity(guide[i]);
                let (tint, support) = sample(raw[i], guide[i], g);
                Feature {
                    g,
                    y: light[i],
                    tint: tint.map(|x| x * support),
                    support,
                }
            }));
            for (row, line) in pixels.chunks_exact_mut(w).enumerate() {
                for (x, pixel) in line.iter_mut().enumerate().take(w - 1).skip(1) {
                    let i = (row + 1) * w + x;
                    *pixel = recover(i, w, guide[start + i], *pixel, features);
                }
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_band_matches_the_single_row_evaluation_including_halos() {
        let (w, h) = (7, 53);
        let mut image: Vec<_> = (0..w * h).map(|i| [0.5 + (i % 11) as f32 * 0.003; 3]).collect();
        let guide = image.clone();
        let mut raw = guide.clone();
        for (i, rgb) in raw.iter_mut().enumerate() {
            rgb[2] += (i % 4) as f32 * 0.001;
        }
        apply(w, &raw, &guide, &mut image);
        for j in 1..h - 1 {
            let span = (j - 1) * w..(j + 2) * w;
            let mut local = guide[span.clone()].to_vec();
            apply(w, &raw[span.clone()], &guide[span], &mut local);
            assert_eq!(local[w..2 * w], image[j * w..(j + 1) * w]);
        }
    }

    #[test]
    fn retains_illumination_tint_without_brightness_noise() {
        let a = [[0.5; 3]; 9];
        let mut raw = [[0.501, 0.5, 0.499]; 9];
        raw[4] = [2.004, 2., 1.996];
        let mut img = [[0.48, 0.50, 0.52]; 9];
        let before = img;
        apply(3, &raw, &a, &mut img);
        assert!(norm(difference(img[4], raw[0])) < 1e-6);
        img[4] = before[4];
        assert_eq!(img, before);
    }

    #[test]
    fn rejects_mismatched_light_unsupported_guide_and_inverted_contrast() {
        let mut a = [[0.5; 3]; 9];
        let mut raw = a;
        let mut img = a;
        raw[4] = [0.7, 0.4, 0.4];
        img[4] = [0.49, 0.5, 0.51];
        apply(3, &raw, &a, &mut img);
        assert_eq!(img[4], [0.49, 0.5, 0.51]);
        raw.fill([0.; 3]);
        raw[4] = a[4];
        apply(3, &raw, &a, &mut img);
        assert_eq!(img[4], [0.49, 0.5, 0.51]);
        a[4] = [0.55; 3];
        img[4] = [0.48; 3];
        apply(3, &a, &a, &mut img);
        assert!(norm(difference(img[4], [0.48; 3])) < 1e-6);
    }

    #[test]
    fn only_restores_common_detail_in_a_continuous_guide() {
        let mut a = [[0.5; 3]; 9];
        a[4] = [0.55; 3];
        let mut img = a;
        apply(3, &a, &a, &mut img);
        assert!(img[4][0] > 0.55 && img[4][0] < 0.557);
        a[0] = [0.; 3];
        img = a;
        apply(3, &a, &a, &mut img);
        assert!(norm(difference(img[4], [0.55; 3])) < 1e-6);
    }
}
