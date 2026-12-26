//! Screen-space footprint of the already traced thin-lens samples.
use super::{
    cpu_lightmix::{Layers, Record},
    cpu_temporal::Defocus,
    dot, CpuCam,
};
use rayon::prelude::*;
use std::ops::Range;

#[derive(Default)]
pub(super) struct Film {
    pub(super) radius: Vec<u8>,
    forward: [f32; 3],
    lens: Defocus,
}

struct Band<'a> {
    radius: &'a mut [u8],
    index: usize,
    forward: [f32; 3],
    lens: Defocus,
}

impl Film {
    pub(super) fn new(cam: &CpuCam, enabled: bool) -> Self {
        let mut film = Self::default();
        film.reset(cam, enabled);
        film
    }

    pub(super) fn reset(&mut self, cam: &CpuCam, enabled: bool) {
        self.radius.clear();
        if enabled && cam.aperture > 0. && cam.focus > 0. {
            self.radius.resize(cam.win.w as usize * cam.win.h as usize, u8::MAX);
            self.forward = cam.fwd;
            self.lens = Defocus::new((cam.aperture, cam.focus), cam.w as usize, cam.half_w);
        }
    }

    // Signed depth orders samples within one pose, never across poses
    // with different optics. Protect the sharpest observation in time.
    pub(super) fn include_pose(&mut self, pose: &Self) {
        if pose.radius.is_empty() {
            self.radius.clear();
            return;
        }
        for (r, &q) in self.radius.iter_mut().zip(&pose.radius) {
            if q.abs_diff(127) < r.abs_diff(127) {
                *r = q;
            }
        }
    }

    pub(super) fn bands_in(
        &mut self,
        range: Range<usize>,
        span: usize,
        count: usize,
    ) -> impl IndexedParallelIterator<Item = impl Record + Send + '_> {
        use rayon::iter::Either;
        let forward = self.forward;
        let lens = self.lens;
        if self.radius.is_empty() {
            Either::Left((0..count).into_par_iter().map(move |_| Band {
                radius: &mut [],
                index: 0,
                forward,
                lens,
            }))
        } else {
            Either::Right(self.radius[range].par_chunks_mut(span).map(move |radius| Band {
                radius,
                index: 0,
                forward,
                lens,
            }))
        }
    }
}

impl Layers for Film {
    fn bands(&mut self, span: usize, count: usize) -> impl IndexedParallelIterator<Item = impl Record + Send + '_> {
        self.bands_in(0..self.radius.len(), span, count)
    }
}

impl Record for Band<'_> {
    #[inline]
    fn pixel(&mut self, index: usize) {
        self.index = index;
    }

    #[inline]
    fn primary(&mut self, distance: f32, direction: [f32; 3]) {
        if let Some(value) = self.radius.get_mut(self.index) {
            let z = distance * dot(direction, self.forward);
            // Keep the nearest visible layer. A sharp foreground protects
            // the background, but a defocused foreground still spreads
            // across an in-focus backdrop. Signed eighths, 255 = no hit.
            let r = if z > 0. { self.lens.radius(z) } else { 0. };
            *value = (*value).min(((127.5 - 8. * r) as u8).min(254));
        }
    }
}

// The widest separable pilot (5) plus the joint pass (9). The same
// dependency radius applies in x and y, including a region render.
pub(crate) const SUPPORT: u32 = 14;
type Rgb = [f32; 3];

#[derive(Clone, Copy)]
struct Kernel {
    blend: f32,
    reach: usize,
    weights: [f32; 10],
}

impl Kernel {
    fn new(code: usize, noise: f32, joint: bool) -> Self {
        let r = if code == 255 {
            0.
        } else {
            code.abs_diff(127) as f32 / 8.
        };
        // A compact pupil is already covered by the pixel filter. Keep
        // in-focus detail out of BOTH sides of the reconstruction.
        let blend = ((r - 1.25) / 1.4).clamp(0., 1.);
        let (sigma, limit) = if joint {
            ((0.625 * r).min(5.), 9)
        } else {
            (((0.13 * r + 0.22 + 0.075 * (r - 4.).max(0.)) * noise).min(2.), 5)
        };
        let reach = ((2.4 * sigma + 0.5) as usize).min(limit);
        let mut weights = [0.; 10];
        weights[0] = 1.;
        for (j, w) in weights.iter_mut().enumerate().take(reach + 1).skip(1) {
            *w = (-0.5 * (j * j) as f32 / (sigma * sigma)).exp();
        }
        Self { blend, reach, weights }
    }
}

#[inline]
fn distance(a: Rgb, b: Rgb) -> f32 {
    let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
}

#[inline]
fn luma(c: Rgb) -> f32 {
    c[0] * 0.25 + c[1] * 0.6 + c[2] * 0.15
}

struct Filter<'a> {
    width: usize,
    radius: &'a [u8],
    kernels: [Kernel; 256],
    precision: f32,
}

impl Filter<'_> {
    fn pass<const JOINT: bool, const X: bool>(&self, dst: &mut [Rgb], src: &[Rgb], albedo: &[Rgb], normal: &[Rgb]) {
        let w = self.width;
        let (len, step) = if X { (w, 1) } else { (src.len() / w, w) };
        dst.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
            for (x, out) in row.iter_mut().enumerate() {
                let i = y * w + x;
                let kernel = &self.kernels[self.radius[i] as usize];
                let c = src[i];
                if kernel.blend == 0. || kernel.reach == 0 {
                    *out = c;
                    continue;
                }
                let pos = if X { x } else { y };
                let start = pos.saturating_sub(kernel.reach);
                let end = (pos + kernel.reach).min(len - 1);
                let mut total = 0.;
                let mut sum = [0.; 3];
                for q in start..=end {
                    let j = i - pos * step + q * step;
                    let mut weight = kernel.weights[q.abs_diff(pos)] * self.kernels[self.radius[j] as usize].blend;
                    if weight == 0. {
                        continue;
                    }
                    let v = src[j];
                    if JOINT {
                        // The pilot suppresses noise in the guides themselves.
                        // Preserve continuous details such as markings, where
                        // neighbouring albedos differ even inside the pupil.
                        let lum = (luma(c) - luma(v)) / (0.015 + luma(c) + luma(v));
                        // Characteristic ranges at 16 spp: 1/32 in linear
                        // reflectance and 1/6 in the averaged normal.
                        let delta = 1024. * distance(albedo[i], albedo[j])
                            + 36. * distance(normal[i], normal[j])
                            + 2.25 * lum * lum;
                        let range = 1. + self.precision * delta;
                        weight /= range * range;
                    }
                    for ch in 0..3 {
                        sum[ch] += weight * v[ch];
                    }
                    total += weight;
                }
                let factor = kernel.blend / total;
                *out = std::array::from_fn(|k| c[k] * (1. - kernel.blend) + sum[k] * factor);
            }
        });
    }

    fn apply<const JOINT: bool>(&self, data: &mut [Rgb], scratch: &mut [Rgb], albedo: &[Rgb], normal: &[Rgb]) {
        self.pass::<JOINT, true>(scratch, data, albedo, normal);
        self.pass::<JOINT, false>(data, scratch, albedo, normal);
    }
}

/// Condition the three *means* before illumination is divided by albedo.
/// Do not touch path samples, progressive sums, or neural denoiser inputs.
/// One plane of scratch is freed before the wavelet ping-pong is allocated.
pub(super) fn prepare(
    width: usize,
    spp: u32,
    radius: &[u8],
    color: &mut [Rgb],
    albedo: &mut [Rgb],
    normal: &mut [Rgb],
) {
    if radius.is_empty() || !radius.iter().any(|&r| r.abs_diff(127) > 10 && r != 255) {
        return;
    }
    debug_assert_eq!(radius.len(), color.len());
    debug_assert_eq!(radius.len(), albedo.len());
    debug_assert_eq!(radius.len(), normal.len());
    // Clean before sharing any values with neighbours, as in the
    // following wavelet pass. Normals, unlike color, can be signed.
    for c in color.iter_mut() {
        *c = c.map(|v| if v.is_finite() { v.max(0.) } else { 0. });
    }
    // Spatial bandwidth scales as the fourth root of inverse sample
    // count. Additional samples progressively narrow the pilot.
    let noise = (16. / spp.max(1) as f32).sqrt().sqrt().min(1.25);
    let mut filter = Filter {
        width,
        radius,
        kernels: std::array::from_fn(|i| Kernel::new(i, noise, false)),
        precision: 1. / (noise * noise),
    };
    let mut scratch = vec![[0.; 3]; radius.len()];
    for data in [&mut *color, &mut *albedo, &mut *normal] {
        filter.apply::<false>(data, &mut scratch, &[], &[]);
    }
    filter.kernels = std::array::from_fn(|i| Kernel::new(i, noise, true));
    filter.apply::<true>(color, &mut scratch, albedo, normal);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn visible_layer_uses_axial_depth_and_ignores_order() {
        let mut r = [u8::MAX; 4];
        let fwd = [0., 0., -1.];
        let mut b = Band {
            radius: &mut r,
            index: 0,
            forward: fwd,
            lens: Defocus::new((0.1, 5.), 1000, 0.5),
        };
        b.primary(10., fwd);
        b.pixel(1);
        b.primary(10., fwd);
        b.primary(5., fwd);
        b.primary(10., fwd);
        b.pixel(2);
        b.primary(10., [0.8660254, 0., -0.5]);
        b.pixel(3);
        b.primary(5., fwd);
        b.primary(4., fwd);
        b.primary(10., fwd);
        assert_eq!(r, [207, 127, 127, 87]);
    }

    #[test]
    fn shutter_uses_the_sharpest_visible_pose() {
        let film = |radius| Film {
            radius,
            ..Default::default()
        };
        let mut exposure = film(vec![40, 130, 215, 255, 255]);
        exposure.include_pose(&film(vec![129, 25, 255, 51, 255]));
        assert_eq!(exposure.radius, [129, 130, 215, 51, 255]);
        exposure.include_pose(&Film::default());
        assert!(exposure.radius.is_empty());
    }

    #[test]
    fn defocus_filters_both_noisy_planes_without_polluting_the_focal_edge() {
        let (w, h) = (73, 37);
        let n = w * h;
        let mut c = vec![[0.2; 3]; n];
        let mut a = vec![[0.1; 3]; n];
        let mut normal = vec![[0., 0., 1.]; n];
        let mut r = vec![207; n];
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                if x < 20 {
                    r[i] = if y == 0 { 255 } else { 137 };
                    c[i] = [if x % 2 == 0 { 12. } else { 0. }; 3];
                    a[i] = [0.8; 3];
                } else if x > 20 + SUPPORT as usize && (x + y) % 2 == 1 {
                    c[i] = [1.; 3];
                    a[i] = [0.3; 3];
                }
            }
        }
        let data = [c.clone(), a.clone(), normal.clone()];
        prepare(w, 16, &r, &mut c, &mut a, &mut normal);
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                if x < 20 {
                    assert_eq!([c[i], a[i], normal[i]], data.each_ref().map(|p| p[i]));
                } else if x == 20 {
                    assert!((c[i][0] - 0.2).abs() < 1e-4);
                } else if x >= 21 + 2 * SUPPORT as usize && x < w - 4 {
                    assert!((c[i][0] - 0.6).abs() < 0.02);
                    assert!((a[i][0] - 0.2).abs() < 0.01);
                }
            }
        }
    }

    #[test]
    fn declared_halo_reproduces_a_cropped_resolve() {
        let (w, h) = (79, 64);
        let n = w * h;
        let pad = SUPPORT as usize;
        let r: Vec<_> = (0..n).map(|i| if i % 13 == 0 { 139 } else { 250 }).collect();
        let film: Vec<_> = (0..n).map(|i| [(i * 313 % 991) as f32 / 991.; 3]).collect();
        let mut big = [film.clone(), film.clone(), film];
        let rect = |i: usize| (i / 43 + 8) * w + i % 43 + 17;
        let mut small = big
            .each_ref()
            .map(|f| (0..43 * 39).map(|i| f[rect(i)]).collect::<Vec<_>>());
        let crop: Vec<_> = (0..43 * 39).map(|i| r[rect(i)]).collect();
        for (data, width, radius) in [(&mut big, w, &r), (&mut small, 43, &crop)] {
            let [c, a, n] = data;
            prepare(width, 4, radius, c, a, n);
        }
        for y in pad..39 - pad {
            for x in pad..43 - pad {
                let k = y * 43 + x;
                assert_eq!(big.each_ref().map(|f| f[rect(k)]), small.each_ref().map(|f| f[k]));
            }
        }
    }
}
