//! A few samples hitting a subpixel highlight can look like separate edges
//! to guided wavelets. Reconstruct their coverage along the contour.
//! All evidence comes from this exposure. There is no previous frame.
use super::{distance2, positive, Planes};
use rayon::prelude::*;

type Rgb = [f32; 3];
const BORDER: usize = 4; // three pixels along the tangent + one for transverse detail
const ROWS: usize = 32;

#[derive(Clone, Copy)]
struct Pixel {
    color: Rgb,
    root: Rgb,
    light: f32,
}

#[inline]
fn energy(c: Rgb) -> f32 {
    0.25 * c[0] + 0.60 * c[1] + 0.15 * c[2]
}

impl Pixel {
    #[inline]
    fn new(c: Rgb) -> Self {
        let color = positive(c);
        Self {
            color,
            root: color.map(f32::sqrt),
            light: (0.018 + energy(color)).sqrt(),
        }
    }
}

#[derive(Default)]
struct Tensor {
    xx: f32,
    xy: f32,
    yy: f32,
}

impl Tensor {
    #[inline]
    fn add(&mut self, x: f32, y: f32) {
        self.xx += x * x;
        self.xy += x * y;
        self.yy += y * y;
    }
}

struct Strip<'a> {
    pixels: &'a [Pixel],
    color: &'a [Rgb],
    albedo: &'a [Rgb],
    normal: &'a [Rgb],
    depth: &'a [f32],
    width: usize,
    strength: f32,
    raw: f32,
}

impl Strip<'_> {
    // A specular line on a smooth surface can have almost no guide gradient.
    // Include the (bounded) relative illumination gradient in the orientation,
    // but use the guides alone to distinguish texture from a single contour.
    fn tensors(&self, i: usize) -> (Tensor, Tensor, f32) {
        let w = self.width;
        let mut light = Tensor::default();
        let mut guides = Tensor::default();
        let mut bend = 0.;
        for row in [i - w, i, i + w] {
            for j in row - 1..=row + 1 {
                let gradient = |d: usize| {
                    let a = self.pixels[j + d].light;
                    let b = self.pixels[j - d].light;
                    (a - b) / (a + b)
                };
                light.add(gradient(1), gradient(w));
                for c in 0..3 {
                    let diff = |a: &[Rgb], d: usize| 0.7 * (a[j + d][c] - a[j - d][c]);
                    let nx = diff(self.normal, 1);
                    let ny = diff(self.normal, w);
                    bend += nx * nx + ny * ny;
                    guides.add(nx, ny);
                    guides.add(diff(self.albedo, 1), diff(self.albedo, w));
                }
            }
        }
        light.xx += guides.xx;
        light.xy += guides.xy;
        light.yy += guides.yy;
        (light, guides, bend)
    }

    #[inline]
    fn compatible(&self, i: usize, j: usize) -> bool {
        let a = self.normal[i];
        let b = self.normal[j];
        a[0] * b[0] + a[1] * b[1] + a[2] * b[2] > 0.
            && (self.depth.is_empty() || (self.depth[i] - self.depth[j]).abs() < 0.05 * self.depth[i].max(0.05))
    }

    fn resolve(&self, i: usize, out: &mut Rgb, focus: f32) {
        let w = self.width;
        let p = self.pixels;
        let center = p[i];
        let mut lo = center.light;
        let mut hi = center.light;
        for j in [i - 1, i + 1, i - w, i + w] {
            lo = lo.min(p[j].light);
            hi = hi.max(p[j].light);
        }
        let contrast = (hi - lo) / hi;
        if !hi.is_finite() || contrast <= 0.034 || distance2(self.normal[i], [0.; 3]) <= 0.01 {
            return;
        }

        let (t, g, bend) = self.tensors(i);
        let guides = g.xx + g.yy;
        // det/trace approximates the small eigenvalue. At a corner or in
        // foliage both directions have structure and neither is safe to mix.
        let crossing = (g.xx * g.yy - g.xy * g.xy).max(0.) / (guides + 1e-5);
        let gate = ((contrast - 0.034) / 0.12).min(1.) * (0.25 / (0.25 + crossing)).powi(2);
        if gate < 0.05 {
            return;
        }

        // Write the minor eigenvector as a unit step on its dominant axis
        // and a signed fraction on the other. This also handles verticals.
        let trace = t.xx + t.yy;
        if !trace.is_finite() {
            return;
        }
        let gap = ((t.xx - t.yy).powi(2) + 4. * t.xy * t.xy).sqrt();
        let coherence = (gap / (trace + 1e-6)).min(1.).sqrt();
        let (across, along) = if t.xx > t.yy { (1, w) } else { (w, 1) };
        let slope = (-2. * t.xy / ((t.xx - t.yy).abs() + gap + 1e-7)).clamp(-1., 1.);
        let shape = bend / (bend + 0.2 + 0.04 * trace);
        let material = guides / (guides + 0.025 + 0.004 * trace);
        let flat = 0.9 * (0.06 / (0.06 + guides)) * (1. - coherence.powi(4)) / (1. + 0.5 * trace);
        let radius = (0.25 + 0.06 * shape) * (1. + slope * slope).sqrt() + flat;
        let falloff = 0.25 / (radius * radius);

        let mut excess = 0.;
        let mut support = 0.;
        let mut sum = [0.; 3];
        let mut transverse = [0.; 3];
        let mut source = [0.; 3];
        let (mut mass, mut raw_mass, mut variation) = (0., 0., 0.);
        let limit = 0.08 / (0.06 + center.light * center.light);
        let mut add = |j: usize, weight: f32| {
            let raw = positive(self.color[j]);
            let trust = weight / (1. + limit * energy(raw));
            let same = self.compatible(j, j - across) && self.compatible(j, j + across);
            for c in 0..3 {
                sum[c] += weight * p[j].root[c];
                source[c] += trust * raw[c];
                transverse[c] += weight
                    * if same {
                        0.5 * (p[j - across].root[c] + p[j + across].root[c])
                    } else {
                        p[j].root[c]
                    };
            }
            mass += weight;
            raw_mass += trust;
        };
        let anchor = (0.67 + 0.33 * material) * (1. - 0.3 * shape);
        add(i, anchor);
        let difference = |j: usize, k: usize| {
            distance2(p[j].color, p[k].color) / (0.04 + energy(p[j].color) + energy(p[k].color)).powi(2)
        };
        let geometry =
            |j: usize, k: usize| distance2(self.normal[j], self.normal[k]) + distance2(self.albedo[j], self.albedo[k]);
        // Symmetric pairs cancel a linear ramp. Reject an entire pair at a
        // discontinuity instead of pulling the edge toward one side.
        for (d, kernel) in [(1, 0.96), (2, 0.77), (3, 0.5)] {
            let s = slope * d as f32;
            let base = (s.floor() as isize).clamp(-3, 2);
            for f in [base, base + 1] {
                let off = (along * d) as isize + across as isize * f;
                let j = i.wrapping_add_signed(off);
                let k = i.wrapping_add_signed(-off);
                if !self.compatible(i, j) || !self.compatible(i, k) {
                    continue;
                }
                let score = difference(j, k) + 0.35 * (1. - shape) * (difference(i, j) + difference(i, k));
                let surface = geometry(j, k);
                let distance = 1. + falloff * (f as f32 - s).powi(2);
                // Test for a highlight brighter than BOTH tangent neighbors.
                // Decide support from the guides, before a bright sample
                // can reject its own darker neighbors on the color test.
                let pair = kernel / (distance * (1. + surface)).powi(2);
                excess += pair * (center.light - p[j].light.max(p[k].light)).max(0.);
                support += pair;
                let agreement = 1. + score * (0.017 + 0.2 * shape) + 0.8 * surface;
                let weight = kernel / (distance * agreement).powi(2);
                variation += weight * (2. * center.light - p[j].light - p[k].light).abs();
                add(j, weight);
                add(k, weight);
            }
        }
        // A noisy reflection inside a smooth surface need not have a single
        // tangent. Only there, permit short cross-axis pairs.
        if flat > 0.14 {
            for d in 1..=2 {
                let (j, k) = (i - d * across, i + d * across);
                if self.compatible(i, j) && self.compatible(i, k) {
                    let weight = (flat - 0.14)
                        / (1. + 20. * geometry(j, k) + 0.18 * (d * d) as f32 + 0.17 * difference(j, k)).powi(2);
                    add(j, weight);
                    add(k, weight);
                }
            }
        }
        if mass <= anchor || !mass.is_finite() || raw_mass <= 0. || !raw_mass.is_finite() {
            return;
        }
        // A constant run has nothing to reconstruct, even next to a step.
        if variation <= 1e-5 * mass * hi && flat <= 0.14 {
            return;
        }
        // Only restore raw coverage where the paired samples agree. Limit
        // transverse contrast recovery to a fraction of the local range.
        let trust = self.raw * coherence * (1. - anchor / mass) * (0.75 + 0.25 * shape) * material * (1. - flat);
        let strength =
            focus * self.strength * gate * (variation / (variation + 0.01 * mass * hi)).max(1. - 0.75 * material);
        let detail = (0.25 + 0.13 * material) * coherence * contrast / (contrast + 0.11);
        let bound = hi - lo;
        // Limit unsupported peaks only on coherent bends. A printed
        // stroke or a reflection on flat glass has no normal gradient.
        let spike = (excess / (support.max(0.55) * center.light) - 0.13).clamp(0., 0.6);
        let retain = 1. - 0.95 * shape * coherence * spike;
        for c in 0..3 {
            let base = center.root[c];
            let mean = base + (0.9 + 0.1 * coherence) * (sum[c] / mass - base);
            let correction = trust * ((source[c] / raw_mass).sqrt() - mean)
                + detail * ((sum[c] - transverse[c]) / mass).clamp(-0.14 * mean, 0.5 * mean);
            let value = base + strength * ((mean + correction) * retain - base).clamp(-bound, bound);
            if value.is_finite() {
                out[c] = value.max(0.).powi(2);
            }
        }
    }
}

pub(super) fn apply(planes: &Planes<'_>, spp: u32, radius: &[u8], image: &mut [Rgb]) {
    let (w, h) = (planes.width as usize, planes.height as usize);
    if w <= 2 * BORDER
        || h <= 2 * BORDER
        || w.checked_mul(h) != Some(image.len())
        || planes.albedo.len() != image.len()
        || planes.normal.len() != image.len()
        || (!radius.is_empty() && radius.len() != image.len())
    {
        return;
    }
    let strength = (16. / spp.max(1) as f32).sqrt();
    // Preserve the original top halo before replacing a strip. This
    // requires only 40 scanlines even in a single-threaded Web worker.
    let mut pixels = Vec::with_capacity((ROWS + 2 * BORDER).min(h) * w);
    pixels.extend(image[..BORDER * w].iter().copied().map(Pixel::new));
    for y in (BORDER..h - BORDER).step_by(ROWS) {
        let end = (y + ROWS).min(h - BORDER);
        let range = (y - BORDER) * w..(end + BORDER) * w;
        pixels.extend(image[y * w..range.end].iter().copied().map(Pixel::new));
        let strip = Strip {
            pixels: &pixels,
            color: &planes.color[range.clone()],
            albedo: &planes.albedo[range.clone()],
            normal: &planes.normal[range.clone()],
            depth: if planes.depth.len() == image.len() {
                &planes.depth[range]
            } else {
                &[]
            },
            width: w,
            strength: strength.min(1.),
            raw: (1. / strength).min(1.),
        };
        image[y * w..end * w]
            .par_chunks_mut(w)
            .enumerate()
            .for_each(|(row, dst)| {
                for (x, out) in dst.iter_mut().enumerate().take(w - BORDER).skip(BORDER) {
                    // Signed eighths of a pixel. The aperture kernel reaches
                    // full strength near 2.7 px. Overlap its ramp to avoid
                    // leaving lightly defocused highlights unprotected.
                    let r = if radius.is_empty() {
                        0
                    } else {
                        radius[(y + row) * w + x].abs_diff(127)
                    };
                    if r < 22 {
                        let focus = (22 - r).min(9) as f32 / 9.;
                        strip.resolve((row + BORDER) * w + x, out, focus);
                    }
                }
            });
        let offset = (end - y) * w;
        pixels.copy_within(offset..offset + BORDER * w, 0);
        pixels.truncate(BORDER * w);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::denoiser::DenoiseBuffers;

    fn image(w: usize, h: usize) -> DenoiseBuffers {
        DenoiseBuffers {
            width: w as u32,
            height: h as u32,
            color: vec![[0.04; 3]; w * h],
            albedo: vec![[0.5; 3]; w * h],
            normal: vec![[0., 0., 1.]; w * h],
            depth: Vec::new(),
        }
    }

    #[test]
    fn reconstructs_an_intermittent_single_pixel_reflection_without_widening_it() {
        let mut b = image(49, 19);
        for x in 0..49 {
            b.color[9 * 49 + x] = [[0.6, 1., 1.5, 0.9][x % 4]; 3];
        }
        let mut out = b.color.clone();
        apply(&b.planes(), 16, &[], &mut out);
        let row = |v: &[Rgb], y: usize| {
            let s = &v[y * 49 + 4..y * 49 + 45];
            let mean = s.iter().map(|p| p[0]).sum::<f32>() / s.len() as f32;
            let error = s.iter().map(|p| (p[0] - mean).abs()).sum::<f32>();
            (mean, error)
        };
        let (mean, error) = row(&out, 9);
        assert!(error < 0.7 * row(&b.color, 9).1, "{error}");
        assert!((0.9..1.2).contains(&mean), "{mean}");
        assert!(row(&out, 8).0 < 0.06 && row(&out, 10).0 < 0.06);
    }

    #[test]
    fn a_short_glint_on_a_bevel_is_not_a_continuous_stripe() {
        let w = 29;
        let mut b = image(w, 17);
        for y in 0..17 {
            let angle = 0.36 * (y as f32 - 8.).clamp(-2., 2.);
            b.normal[y * w..(y + 1) * w].fill([0., angle.sin(), angle.cos()]);
        }
        let edge = 8 * w;
        b.color[edge..edge + w].fill([0.36, 0.14, 0.04]);
        b.color[edge + 14..edge + 16].fill([2.6, 1.1, 0.06]);
        let mut out = b.color.clone();
        apply(&b.planes(), 16, &[], &mut out);
        assert!(out[edge + 14][0] < 1.65);
        assert!(out[edge + 14][0] > out[edge + 11][0]);
        assert!(out[edge + 10][0] > 0.32);
        assert!(out[edge + 14 + w][0] < 0.08);
    }

    #[test]
    fn a_crop_matches_the_whole_image_even_across_an_uneven_strip_boundary() {
        let (w, h) = (29, 91);
        let mut b = image(w, h);
        for (i, c) in b.color.iter_mut().enumerate() {
            *c = [(i * 37 % 89) as f32 * 0.01, 0.5, (i * 53 % 61) as f32 * 0.01];
        }
        let mut whole = b.color.clone();
        apply(&b.planes(), 16, &[], &mut whole);
        let mut crop = image(w, h - 19);
        crop.color.copy_from_slice(&b.color[19 * w..]);
        let mut part = crop.color.clone();
        apply(&crop.planes(), 16, &[], &mut part);
        assert_ne!(part, crop.color);
        assert_eq!(&part[BORDER * w..], &whole[(19 + BORDER) * w..]);
    }

    #[test]
    fn skips_sky_wide_footprints_and_missing_guides() {
        let mut b = image(21, 21);
        for x in 0..21 {
            b.color[10 * 21 + x] = [0.55 + (x % 2) as f32; 3];
        }
        let mut expected = b.color.clone();
        apply(&b.planes(), 16, &[], &mut expected);
        assert_ne!(b.color, expected);
        for code in [0, 105, 114, 117, 127, 137, 140, 149, 255] {
            let mut out = b.color.clone();
            apply(&b.planes(), 16, &vec![code; 441], &mut out);
            assert_eq!(
                &out,
                if (114..=140).contains(&code) {
                    &expected
                } else {
                    &b.color
                }
            );
        }
        let mut out = b.color.clone();
        let mut last = f32::MAX;
        for r in 13..=22 {
            out.copy_from_slice(&b.color);
            apply(&b.planes(), 16, &vec![127 + r; 441], &mut out);
            let delta = distance2(out[220], b.color[220]);
            assert!(delta < last);
            last = delta;
        }
        apply(&b.planes(), 16, &[127; 3], &mut out);
        assert_eq!(out, b.color);
        b.normal.fill([0.; 3]);
        apply(&b.planes(), 16, &[], &mut out);
        assert_eq!(out, b.color);
        b.normal.clear();
        apply(&b.planes(), 16, &[], &mut out);
        assert_eq!(out, b.color);
    }
}
