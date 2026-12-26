//! Estimate shutter coverage without a velocity buffer, extra rays or
//! history. Compare the two halves of this exposure in guide space. At
//! a static wire the spatial gradient is large, but the time change is
//! small. Inside a swept highlight that relationship is reversed.
use rayon::prelude::*;

type Rgb = [f32; 3];
const RADIUS: usize = 4;

#[derive(Default)]
pub(super) struct Opening(Vec<[u8; 6]>);

#[inline]
fn encode(a: Rgb, n: Rgb) -> [u8; 6] {
    let a = a.map(|v| (255. * v + 0.5) as u8);
    let n = n.map(|v| (127.5 * v + 128.) as u8);
    [a[0], a[1], a[2], n[0], n[1], n[2]]
}

#[inline]
fn distance(a: Rgb, b: Rgb) -> f32 {
    (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)
}

impl Opening {
    pub(super) fn capture(albedo: &[Rgb], normal: &[Rgb]) -> Self {
        Self(albedo.iter().zip(normal).map(|(&a, &n)| encode(a, n)).collect())
    }

    pub(super) fn mask(self, steps: u32, w: usize, albedo: &[Rgb], normal: &[Rgb]) -> Vec<u8> {
        if self.0.is_empty() || steps < 4 || w <= 2 * RADIUS || albedo.len() / w <= 2 * RADIUS {
            return Vec::new();
        }
        // All strata have equal duration, even when their ray counts
        // differ. Recover the difference of the two means from the opening
        // and full exposure. For odd counts the second half is longer.
        let scale = steps as f32 / (steps - steps / 2) as f32;
        let mut mask = vec![0; albedo.len()];
        for (i, open) in self.0.into_iter().enumerate() {
            let mean = encode(albedo[i], normal[i]);
            let delta = |k: usize| (open[k] as f32 - mean[k] as f32).powi(2);
            let change =
                (delta(0) + delta(1) + delta(2) + 4. * (delta(3) + delta(4) + delta(5))) * (scale / 255.).powi(2);
            if change <= 0.012 || i < w || i + w >= mask.len() || i % w == 0 || i % w == w - 1 {
                continue;
            }
            let slope = [i - 1, i + 1, i - w, i + w]
                .iter()
                .map(|&j| distance(albedo[i], albedo[j]) + distance(normal[i], normal[j]))
                .sum::<f32>()
                * 0.25;
            // Require more than a pixel's worth of change, including a
            // floor for quantisation and subpixel jitter. Ramp up to 6x.
            let ratio = change / (slope + 0.012);
            mask[i] = ((ratio - 1.) * (255. / 5.) + 0.5) as u8;
        }
        mask
    }
}

/// Pool only the radiance of moving samples. Keep the original coverage
/// guides for edge reconstruction. Four source rows survive each strip.
pub(in crate::pathtracer) fn prepare(
    w: usize,
    spp: u32,
    aperture: &[u8],
    mut mask: Vec<u8>,
    color: &mut [Rgb],
    albedo: &[Rgb],
    normal: &[Rgb],
) {
    if mask.is_empty() {
        return;
    }
    for (m, &r) in mask.iter_mut().zip(aperture) {
        if r.abs_diff(127) > 10 {
            *m = 0;
        }
    }
    if mask.iter().all(|&m| m == 0) {
        return;
    }
    let h = color.len() / w;
    let strength = (16. / spp.max(1) as f32).sqrt().min(1.);
    const ROWS: usize = 32;
    let mut window = Vec::with_capacity((ROWS + 2 * RADIUS).min(h) * w);
    window.extend_from_slice(&color[..RADIUS * w]);
    for y in (RADIUS..h - RADIUS).step_by(ROWS) {
        let end = (y + ROWS).min(h - RADIUS);
        let base = (y - RADIUS) * w;
        window.extend_from_slice(&color[y * w..(end + RADIUS) * w]);
        color[y * w..end * w]
            .par_chunks_mut(w)
            .enumerate()
            .for_each(|(dy, row)| {
                for x in RADIUS..w - RADIUS {
                    let i = (y + dy) * w + x;
                    if mask[i] == 0 {
                        continue;
                    }
                    let mut sum = [0.; 3];
                    let mut mass = 0.;
                    for yy in y + dy - RADIUS..=y + dy + RADIUS {
                        for xx in x - RADIUS..=x + RADIUS {
                            let j = yy * w + xx;
                            let d2 = x.abs_diff(xx).pow(2) + (y + dy).abs_diff(yy).pow(2);
                            if mask[j] == 0 {
                                continue;
                            }
                            let g = 14. * distance(albedo[i], albedo[j]) + 9. * distance(normal[i], normal[j]);
                            if g > 4. {
                                continue;
                            }
                            let support = mask[j] as f32 / 255.;
                            let weight = support / ((1. + 0.09 * d2 as f32) * (1. + g)).powi(2);
                            for c in 0..3 {
                                sum[c] += weight * window[j - base][c];
                            }
                            mass += weight;
                        }
                    }
                    let blend = strength * (mask[i] as f32 / 255.);
                    for (v, s) in row[x].iter_mut().zip(sum) {
                        if s.is_finite() && mass > 0. {
                            *v += blend * (s / mass - *v);
                        }
                    }
                }
            });
        let offset = (end - y) * w;
        window.copy_within(offset..offset + RADIUS * w, 0);
        window.truncate(RADIUS * w);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn change_is_measured_relative_to_space_and_the_lengths_of_both_halves() {
        let w = 17;
        let n = vec![[0., 1., 0.]; w * w];
        let early = vec![[0.2; 3]; w * w];
        let mut average = early.clone();
        let i = (w * w) / 2;
        assert!(Opening::capture(&early, &n).mask(2, w, &average, &n).is_empty());
        assert_eq!(Opening::capture(&early, &n).mask(8, w, &average, &n)[i], 0);
        average.fill([0.26; 3]);
        let even = Opening::capture(&early, &n).mask(8, w, &average, &n)[i];
        assert!(even > 0 && even < 255);
        average.fill([0.272; 3]); // two early poses, three late, same 0.12 shift
        let odd = Opening::capture(&early, &n).mask(5, w, &average, &n)[i];
        assert!(odd.abs_diff(even) <= 8);
        average[i + 1] = [1.; 3];
        assert_eq!(Opening::capture(&early, &n).mask(5, w, &average, &n)[i], 0);
    }

    #[test]
    fn a_swept_reflection_gets_no_light_from_fixed_or_defocused_neighbors() {
        let w = 25;
        let h = 73;
        let a = vec![[0.5; 3]; w * h];
        let n = vec![[0., 0., 1.]; w * h];
        let mut colors: Vec<_> = (0..w * h).map(|i| [if i % 2 == 0 { 0.1 } else { 0.9 }; 3]).collect();
        let mut mask = vec![255; w * h];
        let mut aperture = vec![127; w * h];
        for y in 0..h {
            mask[y * w + 11] = 0;
            colors[y * w + 11] = [100.; 3];
            aperture[y * w + 13] = 143;
            colors[y * w + 13] = [200.; 3];
        }
        prepare(w, 16, &aperture, mask, &mut colors, &a, &n);
        for y in RADIUS..h - RADIUS {
            assert_eq!(colors[y * w + 11], [100.; 3]);
            assert!((colors[y * w + 12][0] - 0.5).abs() < 0.06);
            assert_eq!(colors[y * w + 13], [200.; 3]);
        }
        assert_eq!(colors[34 * w + 12], colors[36 * w + 12]);
    }
}
