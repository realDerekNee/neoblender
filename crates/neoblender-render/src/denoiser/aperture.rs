//! Reconstruct two kinds of defocused detail from this exposure alone.
//! Read the narrow, already aperture-filtered planes. Never gather from
//! another output pixel. In particular this cannot propagate highlights
//! down a scanline or across frames, and needs no further image allocation.
use super::{distance2, Planes};
use rayon::prelude::*;

type Rgb = [f32; 3];

struct Footprint<'a> {
    src: &'a [Rgb],
    normal: &'a [Rgb],
    albedo: &'a [Rgb],
    radius: &'a [u8],
    width: usize,
    strength: f32,
}

#[inline]
fn light(c: Rgb) -> f32 {
    (0.025 + 0.25 * c[0] + 0.6 * c[1] + 0.15 * c[2]).max(0.025)
}

#[inline]
fn delta(v: &[Rgb], i: usize, d: usize) -> f32 {
    distance2(v[i], v[i - d]) + distance2(v[i], v[i + d])
}

#[derive(Default)]
struct Pairs {
    rgb: Rgb,
    mass: f32,
}

impl Pairs {
    #[inline]
    fn add(&mut self, src: &[Rgb], i: usize, d: usize, weight: f32) {
        self.mass += 2. * weight;
        for (k, v) in self.rgb.iter_mut().enumerate() {
            *v += (src[i - d][k] + src[i + d][k]) * weight;
        }
    }

    #[inline]
    fn restore(&self, out: &mut Rgb, center: Rgb, mix: f32, limit: f32) {
        let inv = 1. / (1. + self.mass);
        for k in 0..3 {
            let target = (center[k] + self.rgb[k]) * inv;
            let value = out[k] + mix * (target - out[k]).clamp(-limit, limit);
            if value.is_finite() {
                out[k] = value.max(0.);
            }
        }
    }
}

impl Footprint<'_> {
    // Radius is signed, in eighths of a pixel. Reject a pair if either
    // side belongs to the sky, the focal plane or a different depth band.
    #[inline]
    fn accepts(&self, i: usize, d: usize) -> bool {
        let matches = |r: u8| r != 255 && r.abs_diff(127) > 13 && r.abs_diff(self.radius[i]) < 20;
        matches(self.radius[i - d]) && matches(self.radius[i + d])
    }

    // A small pupil can still resolve flutes even when the two wider
    // wavelet scales average across them. Measure both sides of a normal
    // profile (its first derivative alone vanishes at a ridge centre).
    // Accumulate along its quiet axis, never across a printed mark.
    fn ridges(&self, i: usize, radius: f32, out: &mut Rgb) {
        let w = self.width;
        let profile = |step| delta(self.normal, i, step) + delta(self.normal, i, 2 * step);
        let dx = profile(1);
        let dy = profile(w);
        // A hard threshold on a noisy normal profile makes weak ridges
        // switch on alternate frames. Ramp in over the same energy band
        // independently of orientation. A flat patch still exits early.
        let energy = dx + dy;
        if energy <= 0.01 {
            return;
        }
        let axis = |u, v, a, b| if u < v { (v, u, a) } else { (u, v, b) };
        let straight = axis(dx, dy, 1, w);
        let diagonal = axis(0.7 * profile(w + 1), 0.7 * profile(w - 1), w + 1, w - 1);
        let (across, along, step) = if straight.1 <= diagonal.1 { straight } else { diagonal };
        let paint = delta(self.albedo, i, 1) + delta(self.albedo, i, w);
        let relief = ((energy - 0.01) / 0.04).min(1.);
        let trust = ((across - 1.5 * along - 0.004) / 0.018).clamp(0., 1.) / ((1. + 180. * paint) * (1. + 3. * along));
        if trust < 0.05 {
            return;
        }
        let mut pairs = Pairs::default();
        let l = light(self.src[i]);
        let scale = 0.12 / (l * l);
        // Use a shorter gather and reject bends within the chosen
        // direction more strongly than the initial axis estimate.
        for t in 1..=7 {
            let d = t * step;
            if !self.accepts(i, d) {
                break;
            }
            let range =
                1. + 24. * delta(self.normal, i, d) + 240. * delta(self.albedo, i, d) + scale * delta(self.src, i, d);
            pairs.add(self.src, i, d, 1. / (range * range));
        }
        let band = ((radius - 1.75) / 0.75).min(1.) * ((5.5 - radius) * 0.5).min(1.);
        // Cap the residual in linear light. Do not sharpen isolated glints.
        let mix = relief * 1.4 * self.strength * band * trust * (pairs.mass / 5.).min(1.);
        pairs.restore(out, self.src[i], mix, 0.17 * l);
    }

    // Errors in a broad pupil are correlated over several pixels. Gather
    // beyond that distance only along a continuous material boundary.
    // The farthest tap reads the pre-wavelet planes at 30 px, inside the
    // existing 32 px filter margin. No extra crop padding is needed.
    fn broad(&self, i: usize, radius: f32, border: usize, out: &mut Rgb) {
        const D: usize = 10;
        if border < D {
            return;
        }
        let guide = |d| 400. * delta(self.normal, i, d) + 1024. * delta(self.albedo, i, d);
        let gx = guide(D);
        let gy = guide(D * self.width);
        let contrast = gx.max(gy);
        if contrast <= 1. || gx.min(gy) > 5. {
            return;
        }
        let l = light(self.src[i]);
        let scale = 1. / (l * l);
        let mut pairs = Pairs::default();
        let mut add = |d, cost| {
            if !self.accepts(i, d) {
                return 0.;
            }
            let range = 1. + cost + scale * delta(self.src, i, d);
            let weight = 1. / (range * range);
            pairs.add(self.src, i, d, weight);
            weight
        };
        let w = self.width;
        let mut best = 0.;
        let mut axis = 1;
        for (step, cost) in [
            (1, gx),
            (w, gy),
            (w - 1, guide(D * (w - 1))),
            (w + 1, guide(D * (w + 1))),
        ] {
            let score = add(D * step, cost);
            if score > best {
                best = score;
                axis = step;
            }
        }
        if best < 0.01 {
            return;
        }
        for t in [2 * D, 3 * D] {
            if t > border || add(t * axis, guide(t * axis)) < 0.01 {
                break;
            }
        }
        let mix = self.strength
            * ((radius - 5.5) / 3.).min(1.)
            * (pairs.mass * 0.8).min(1.)
            * ((contrast - 1.) * 0.5).min(1.);
        pairs.restore(out, self.src[i], mix, 0.5 * l);
    }
}

pub(super) fn apply(planes: &Planes<'_>, spp: u32, radius: &[u8], image: &mut [Rgb]) {
    let (w, h) = (planes.width as usize, planes.height as usize);
    if radius.is_empty()
        || w < 17
        || h < 17
        || w.checked_mul(h) != Some(image.len())
        || [
            radius.len(),
            planes.color.len(),
            planes.albedo.len(),
            planes.normal.len(),
        ]
        .iter()
        .any(|&n| n != image.len())
    {
        return;
    }
    let lens = Footprint {
        src: planes.color,
        normal: planes.normal,
        albedo: planes.albedo,
        radius,
        width: w,
        strength: (16. / spp.max(16) as f32).sqrt().sqrt(),
    };
    image.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let vertical = y.min(h - 1 - y);
        if vertical < 8 {
            return;
        }
        for (x, out) in row.iter_mut().enumerate().take(w - 8).skip(8) {
            let i = y * w + x;
            let code = radius[i];
            let r = code.abs_diff(127);
            if code == 255 || r <= 14 {
                continue;
            }
            if r < 44 {
                lens.ridges(i, r as f32 / 8., out);
            } else if r > 44 {
                lens.broad(i, r as f32 / 8., vertical.min(x).min(w - 1 - x), out);
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::denoiser::DenoiseBuffers;

    fn surface(w: usize, h: usize) -> DenoiseBuffers {
        DenoiseBuffers {
            width: w as u32,
            height: h as u32,
            color: vec![[0.4; 3]; w * h],
            normal: vec![[0., 0., 1.]; w * h],
            albedo: vec![[0.3; 3]; w * h],
            depth: Vec::new(),
        }
    }

    #[test]
    fn quiet_axis_restores_resolved_ridges_without_growing_a_printed_edge() {
        for vertical in [false, true] {
            let w = 41;
            let mut p = surface(w, w);
            let mut radius = vec![127 - 3 * 8; w * w];
            let at = |x: usize, y: usize| if vertical { y * w + x } else { x * w + y };
            for y in 0..w {
                for x in 0..w {
                    let i = at(x, y);
                    let band = if x % 4 < 2 { 1. } else { -1. };
                    p.normal[i][0] = band * 0.18;
                    p.color[i] = [0.4 + 0.04 * band; 3];
                    if x >= 29 {
                        p.albedo[i] = [0.95; 3];
                    }
                    if x == 24 {
                        radius[i] = 127;
                    }
                    if x == 26 {
                        radius[i] = 255;
                    }
                }
            }
            let mut filtered = vec![[0.4; 3]; w * w];
            apply(&p.planes(), 16, &radius, &mut filtered);
            assert!(filtered[at(20, 19)][0] > 0.43);
            assert!(filtered[at(22, 19)][0] < 0.37);
            for x in [24, 26, 28, 29] {
                assert_eq!(filtered[at(x, 19)], [0.4; 3]);
            }
        }
    }

    #[test]
    fn a_weak_flute_does_not_blink_at_the_normal_energy_cutoff() {
        let w = 23;
        let mid = w / 2;
        let radius = vec![127 + 24; w * w];
        let sample = |slope: f32| {
            let mut scene = surface(w, w);
            for y in 0..w {
                for x in 0..w {
                    let i = y * w + x;
                    if x == mid {
                        scene.color[i] = [0.44; 3];
                    } else {
                        scene.normal[i][0] = slope;
                    }
                }
            }
            let mut output = vec![[0.4; 3]; w * w];
            apply(&scene.planes(), 16, &radius, &mut output);
            output[mid * w + mid][0]
        };
        // Four cross-ridge comparisons straddle 0.02 total energy.
        let a = sample(0.070);
        let b = sample(0.071);
        assert!(a > 0.405 && b > a);
        assert!(b - a < 0.002, "{a} to {b}");
        assert_eq!(sample(0.0), 0.4);
    }

    #[test]
    fn broad_filter_rejects_a_broken_pair_and_the_far_side_of_focus() {
        let w = 75;
        let mut p = surface(w, w);
        let mid = w / 2;
        let i = mid * w + mid;
        for y in 0..w {
            for x in 0..w {
                if y.abs_diff(mid) > 6 {
                    p.albedo[y * w + x] = [0.9; 3];
                }
                if x.abs_diff(mid) < 6 {
                    p.color[y * w + x] = [0.45; 3];
                }
            }
        }
        for rejected in [None, Some(127), Some(255), Some(127 + 80)] {
            let mut radius = vec![127 - 80; w * w];
            if let Some(r) = rejected {
                radius[i - 10] = r;
            }
            let mut dst = p.color.clone();
            apply(&p.planes(), 16, &radius, &mut dst);
            if rejected.is_some() {
                assert_eq!(dst[i], p.color[i]);
            } else {
                assert!((0.4..0.42).contains(&dst[i][0]));
            }
            assert_eq!(dst[i % w], p.color[i % w]);
        }
    }

    #[test]
    fn flat_or_incomplete_inputs_are_noops_including_narrow_images() {
        for w in [1, 16, 17, 20, 21, 39, 40, 41, 60, 61, 96] {
            let mut p = surface(w, w);
            let mut radius = vec![127 + 96; w * w];
            let mut dst = vec![[0.2; 3]; w * w];
            let expected = dst.clone();
            apply(&p.planes(), 16, &radius, &mut dst);
            p.normal.truncate(1);
            apply(&p.planes(), 16, &radius, &mut dst);
            radius.pop();
            apply(&p.planes(), 16, &radius, &mut dst);
            assert_eq!(dst, expected);
        }
    }

    #[test]
    fn reconstruction_is_identical_inside_the_existing_crop_margin() {
        const W: usize = 105;
        const SIDE: usize = 73;
        let mut big = surface(W, W);
        let mut small = surface(SIDE, SIDE);
        let mut radius = vec![207; W * W];
        for i in 0..W * W {
            let (x, y) = (i % W, i / W);
            let shape = ((y as i32 - 52).abs() as f32 * 0.06).min(1.);
            big.normal[i][0] = shape;
            big.color[i] = [0.2 + ((x * 53 + y * 17) % 101) as f32 * 0.0009; 3];
            if y < 10 {
                radius[i] = 255;
            }
        }
        let original = |i: usize| (i / SIDE + 16) * W + i % SIDE + 16;
        let mut cropped = vec![0u8; SIDE * SIDE];
        for (i, r) in cropped.iter_mut().enumerate() {
            let j = original(i);
            *r = radius[j];
            small.normal[i] = big.normal[j];
            small.color[i] = big.color[j];
        }
        let mut full = big.color.clone();
        let mut part = small.color.clone();
        apply(&big.planes(), 16, &radius, &mut full);
        apply(&small.planes(), 16, &cropped, &mut part);
        assert_ne!(full[52 * W + 52], big.color[52 * W + 52]);
        for y in 32..SIDE - 32 {
            for x in 32..SIDE - 32 {
                let i = y * SIDE + x;
                assert_eq!(full[original(i)], part[i]);
            }
        }
    }
}
