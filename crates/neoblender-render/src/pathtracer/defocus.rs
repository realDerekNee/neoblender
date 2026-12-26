//! Screen-space footprint of the already traced thin-lens samples.
use super::{
    cpu_lightmix::{Layers, Record},
    cpu_temporal::Defocus,
    dot, CpuCam,
};
use rayon::prelude::*;
use std::ops::Range;

mod joint;
mod pilot;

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

// Pilot (5), joint pass (9) and a final one-pixel symmetric pair.
// The same dependency radius applies in x and y, including a crop.
pub(crate) const SUPPORT: u32 = 15;
pub(crate) const REVISION: u32 = 3;
type Rgb = [f32; 3];

#[derive(Clone, Copy)]
struct Kernel {
    blend: f32,
    pair: f32,
    guide_scale: f32,
    reach: usize,
    weights: [f32; 10],
}

impl Kernel {
    fn joint(code: usize, noise: f32, guided: bool) -> Self {
        let mut kernel = Self::new(code, noise, true);
        if guided {
            // Only the guided path reconstructs structure after the wavelet
            // passes. Preserve the distinct normals it needs in small pupils.
            let r = code.abs_diff(127) as f32 / 8.;
            kernel.guide_scale = 1. + 5. * ((r - 1.75) / 0.75).clamp(0., 1.) * ((5.5 - r) * 0.5).clamp(0., 1.);
        }
        kernel
    }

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
            // Reserve part of the narrow kernel for edge-aligned taps.
            let pilot = 0.9 + 0.1 * ((r - 4.) / 3.).clamp(0., 1.);
            (
                ((0.13 * r + 0.22 + 0.075 * (r - 4.).max(0.)) * noise * pilot).min(2.),
                5,
            )
        };
        let reach = ((2.4 * sigma + 0.5) as usize).min(limit);
        let mut weights = [0.; 10];
        weights[0] = 1.;
        for (j, w) in weights.iter_mut().enumerate().take(reach + 1).skip(1) {
            *w = (-0.5 * (j * j) as f32 / (sigma * sigma)).exp();
        }
        Self {
            blend,
            pair: (r - 1.5).clamp(0., 1.),
            // In large circles of confusion a single material may cover
            // only a small part of the pupil. Trust its noisy mean less.
            guide_scale: 1. - 0.5 * ((r - 5.5) / 3.5).clamp(0., 1.),
            reach,
            weights,
        }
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
                        let range = 1. + self.precision * kernel.guide_scale * delta;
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

    // A thin rim can be lost between separable passes. Compare opposite
    // neighbours across four axes. A smooth direction along the rim has
    // low contrast across its endpoints AND relative to the centre. A
    // pair crossing an edge has high contrast. Reject the whole pair if
    // either end is in focus, keeping the filter centred at silhouettes.
    fn along_edges(&self, src: &mut [Rgb], scratch: &mut [Rgb]) {
        let w = self.width;
        let h = src.len() / w;
        let gate = |i: usize| self.kernels[self.radius[i] as usize].pair;
        scratch.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
            for (x, out) in row.iter_mut().enumerate() {
                let i = y * w + x;
                let v = src[i];
                *out = v;
                let blend = gate(i);
                if blend == 0. || x == 0 || x + 1 == w || y == 0 || y + 1 == h {
                    continue;
                }
                let scale = 0.022 + luma(v).abs();
                let mut sum = 0.;
                let mut total = [0.; 3];
                for step in [1, w, w + 1, w - 1] {
                    let strength = gate(i - step) * gate(i + step);
                    if strength == 0. {
                        continue;
                    }
                    let a = src[i - step];
                    let b = src[i + step];
                    let contrast = distance(a, b) + 0.25 * (distance(v, a) + distance(v, b));
                    let range = 1. + contrast / (scale * scale);
                    let axial = if step == 1 || step == w { 1. } else { 0.55 };
                    let weight = axial * strength / (range * range);
                    sum += weight;
                    total[0] += (a[0] + b[0]) * weight;
                    total[1] += (a[1] + b[1]) * weight;
                    total[2] += (a[2] + b[2]) * weight;
                }
                // Leave isolated marks unchanged as all pair weights vanish.
                if sum > 0. {
                    let mix = 0.75 * blend / (sum + 0.06);
                    let f = |c: usize| v[c] + mix * (0.5 * total[c] - v[c] * sum);
                    *out = [f(0), f(1), f(2)];
                }
            }
        });
        src.copy_from_slice(scratch);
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
    guided: bool,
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
    // Cap both the pilot's row window and the longer joint scanline.
    let streamed = cfg!(target_arch = "wasm32") && width.max(radius.len() / width) <= 8192;
    if streamed {
        pilot::apply(&filter, color, albedo, normal);
    }
    let mut scratch = vec![[0.; 3]; radius.len()];
    if !streamed {
        for data in [&mut *color, &mut *albedo, &mut *normal] {
            filter.apply::<false>(data, &mut scratch, &[], &[]);
        }
    }
    filter.kernels = std::array::from_fn(|i| Kernel::joint(i, noise, guided));
    if streamed {
        joint::apply(&filter, color, albedo, normal);
    } else {
        filter.apply::<true>(color, &mut scratch, albedo, normal);
    }
    // Colour and albedo are divided in the next stage. Apply the same
    // reconstruction to both, without modifying the signed normal plane.
    filter.along_edges(color, &mut scratch);
    filter.along_edges(albedo, &mut scratch);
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
        prepare(w, 16, true, &r, &mut c, &mut a, &mut normal);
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
    fn symmetric_taps_follow_a_thin_rim_without_borrowing_the_background() {
        for step in [1, 4, 5, 6] {
            // One dim sample between brighter neighbours on the rim,
            // against a contrasting, much brighter surface.
            let mut rgb = [[10.; 3]; 25];
            rgb[12] = [0.8; 3];
            rgb[12 - step] = [1.; 3];
            rgb[12 + step] = [1.; 3];
            let filter = Filter {
                width: 5,
                radius: &[207; 25],
                kernels: std::array::from_fn(|i| Kernel::new(i, 1., true)),
                precision: 1.,
            };
            filter.along_edges(&mut rgb, &mut [[0.; 3]; 25]);
            assert!((0.91..0.96).contains(&rgb[12][0]), "{step}: {:?}", rgb[12]);
            assert_eq!(rgb[12], [rgb[12][0]; 3]);
        }
    }

    #[test]
    fn incomplete_pairs_cannot_shift_a_silhouette_or_wrap_across_rows() {
        for width in [1, 3, 9] {
            // The centre can see four defocused neighbours but every
            // opposite endpoint is sharp or a miss. Border taps would
            // also be incomplete on single-row and single-column crops.
            let mut radius = [207; 9];
            radius[..4].copy_from_slice(&[127, 255, 120, 137]);
            let filter = Filter {
                width,
                radius: &radius,
                kernels: std::array::from_fn(|i| Kernel::new(i, 1., true)),
                precision: 1.,
            };
            let mut rgb = [[1.; 3]; 9];
            rgb[4] = [0.55; 3];
            let original = rgb;
            filter.along_edges(&mut rgb, &mut [[0.; 3]; 9]);
            assert_eq!(rgb, original);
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
            prepare(width, 4, true, radius, c, a, n);
        }
        for y in pad..39 - pad {
            for x in pad..43 - pad {
                let k = y * 43 + x;
                assert_eq!(big.each_ref().map(|f| f[rect(k)]), small.each_ref().map(|f| f[k]));
            }
        }
    }
}
