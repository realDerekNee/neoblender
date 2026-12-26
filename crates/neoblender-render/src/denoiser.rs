use rayon::prelude::*;

/// Low-count previews benefit from a final, broad pass on uniform surfaces.
pub(crate) const PREVIEW_GUIDED_MAX_SPP: u32 = 16;

/// Input AOV buffers for edge-aware A-Trous wavelet denoising.
#[derive(Debug, Clone)]
pub struct DenoiseBuffers {
    pub width: u32,
    pub height: u32,
    pub color: Vec<[f32; 3]>,
    pub albedo: Vec<[f32; 3]>,
    pub normal: Vec<[f32; 3]>,
    pub depth: Vec<f32>,
}

// LightMix holds its guide planes for the next edit. Borrow them through
// the complete filter pipeline without making two full-frame copies.
pub(crate) struct Planes<'a> {
    pub width: u32,
    pub height: u32,
    pub color: &'a [[f32; 3]],
    pub albedo: &'a [[f32; 3]],
    pub normal: &'a [[f32; 3]],
    pub depth: &'a [f32],
}

impl DenoiseBuffers {
    fn planes(&self) -> Planes<'_> {
        Planes {
            width: self.width,
            height: self.height,
            color: &self.color,
            albedo: &self.albedo,
            normal: &self.normal,
            depth: &self.depth,
        }
    }
}

impl Planes<'_> {
    pub(crate) fn atrous(&self, passes: usize) -> Vec<[f32; 3]> {
        denoise(self, passes, None)
    }

    pub(crate) fn guided(&self, samples: u32) -> Vec<[f32; 3]> {
        denoise(self, 3, Some(samples.max(1)))
    }
}

/// Multi-pass Edge-Aware A-Trous Wavelet / Joint Bilateral Denoiser (step sizes 1, 2, 4, 8...).
///
/// Preserves sharp silhouette boundaries, normal creases, and albedo texture edges while
/// aggressively smoothing Monte Carlo illumination noise across smooth surfaces.
pub fn denoise_atrous(buffers: &DenoiseBuffers, passes: usize) -> Vec<[f32; 3]> {
    buffers.planes().atrous(passes)
}

/// Sample-aware A-Trous preview for averaged CPU or worker films.
///
/// Uses local illumination variance and both albedo and normal guides.
/// At up to 16 samples a fourth scale cleans low-frequency noise on
/// flat surfaces. A missing guide selects the ordinary three-pass filter.
pub fn denoise_guided(buffers: &DenoiseBuffers, samples: u32) -> Vec<[f32; 3]> {
    buffers.planes().guided(samples)
}

fn denoise(buffers: &Planes<'_>, passes: usize, guided_spp: Option<u32>) -> Vec<[f32; 3]> {
    let w = buffers.width as usize;
    let h = buffers.height as usize;
    let total = buffers.color.len();
    if total == 0 || w.checked_mul(h) != Some(total) {
        return buffers.color.to_vec();
    }
    let num_passes = passes.clamp(1, 5);

    // The filtered pixels keep their primary albedo. Separate it from
    // lighting on surfaces while leaving the background untouched.
    let has_albedo = buffers.albedo.len() == total;
    let has_normal = buffers.normal.len() == total;
    let has_depth = buffers.depth.len() == total;
    let guided = guided_spp.filter(|_| has_normal && has_albedo);
    let mut ping = sanitize_and_despike(buffers.color, w, h);
    // Classify background once. Zero stays background for every pass.
    // After demodulation, reuse the same byte for the noise estimate.
    let mut geometry: Vec<u8> = if has_normal {
        // A normal averaged over multiple surfaces may be short. Retain
        // mixed silhouettes in guided mode, but leave sky pixels alone.
        let min_len2 = if guided.is_some() { 0.01 } else { 0.25 };
        let mask: Vec<_> = buffers
            .normal
            .iter()
            .map(|n| u8::from(n[0] * n[0] + n[1] * n[1] + n[2] * n[2] > min_len2))
            .collect();
        if !mask.contains(&1) {
            return ping;
        }
        mask
    } else {
        Vec::new()
    };
    if has_albedo {
        ping.par_iter_mut()
            .zip(buffers.albedo)
            .enumerate()
            .for_each(|(i, (c, a))| {
                if !has_normal || geometry[i] != 0 {
                    *c = [c[0] / a[0].max(0.08), c[1] / a[1].max(0.08), c[2] / a[2].max(0.08)];
                }
            });
    }
    // The plane layout is fixed for all taps and all passes. Depth and
    // albedo edge weights apply only when we also have a normal guide.
    ping = if let Some(spp) = guided {
        estimate_noise(&ping, &mut geometry, w, h, spp);
        // Even at four scales the dependency radius stays inside the
        // 32 px region margin (30 kernel + 1 noise + 1 despike).
        let scales = if spp <= PREVIEW_GUIDED_MAX_SPP { 4 } else { 3 };
        if has_depth {
            filter::<true, true, true, true>(buffers, ping, &geometry, scales, spp)
        } else {
            filter::<true, true, false, true>(buffers, ping, &geometry, scales, spp)
        }
    } else {
        match (has_normal, has_albedo, has_depth) {
            (false, _, _) => filter::<false, false, false, false>(buffers, ping, &geometry, num_passes, 0),
            (true, false, false) => filter::<true, false, false, false>(buffers, ping, &geometry, num_passes, 0),
            (true, false, true) => filter::<true, false, true, false>(buffers, ping, &geometry, num_passes, 0),
            (true, true, false) => filter::<true, true, false, false>(buffers, ping, &geometry, num_passes, 0),
            (true, true, true) => filter::<true, true, true, false>(buffers, ping, &geometry, num_passes, 0),
        }
    };

    // Remodulate denoised illumination with crisp primary albedo
    if has_albedo {
        ping.par_iter_mut()
            .zip(buffers.albedo.par_iter())
            .enumerate()
            .for_each(|(i, (c, a))| {
                if !has_normal || geometry[i] != 0 {
                    c[0] *= a[0].max(0.08);
                    c[1] *= a[1].max(0.08);
                    c[2] *= a[2].max(0.08);
                }
            });
    }

    ping
}

#[inline]
fn distance2(a: [f32; 3], b: [f32; 3]) -> f32 {
    let x = a[0] - b[0];
    let y = a[1] - b[1];
    let z = a[2] - b[2];
    x * x + y * y + z * z
}

#[inline]
fn luminance(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

// The mixed second difference of a 2x2 patch cancels a linear light
// ramp. Its variance is four times the variance of independent noise.
// Combine the four patches around the pixel to distinguish noisy indirect
// light from a smooth gradient. Normalize by local energy and compensate
// for sample averaging. Codes 1..=255 share the existing geometry mask.
fn estimate_noise(src: &[[f32; 3]], mask: &mut [u8], w: usize, h: usize, spp: u32) {
    if w < 3 || h < 3 {
        return;
    }
    mask.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        if y == 0 || y + 1 == h {
            return;
        }
        for x in 1..w - 1 {
            if row[x] == 0 {
                continue;
            }
            let i = y * w + x;
            let center = luminance(src[i]);
            let sides = [i - 1, i - w, i + 1, i + w].map(|j| luminance(src[j]));
            let mut variance = 0.;
            let mut signal = 0.;
            for (k, j) in [i - w - 1, i - w + 1, i + w + 1, i + w - 1].into_iter().enumerate() {
                let opposite = luminance(src[j]);
                let edge = sides[k] + sides[(k + 1) % 4];
                let diagonal = center + opposite;
                let mean = (diagonal + edge) * 0.25;
                variance += (diagonal - edge).powi(2) * 0.25;
                signal += mean * mean + 0.02;
            }
            let energy = variance * spp as f32;
            let noise = energy / (energy + 1.5 * signal);
            row[x] = 1 + (noise * 254. + 0.5) as u8;
        }
    });
}

// For averaged, non-unit normals a dot product alone rejects even two
// identical guides. Squared distance still distinguishes a real crease.
#[inline]
fn normal_weight<const GUIDED: bool>(a: [f32; 3], b: [f32; 3], pass: usize) -> f32 {
    if GUIDED {
        let similarity = (1. - 0.5 * distance2(a, b)).max(0.);
        if similarity < 0.1 {
            return 0.;
        }
        let weight = similarity.powi(4);
        match pass {
            0 => weight,
            // At stride eight, avoid averaging across a bevel or curve.
            3 => weight.powi(64),
            _ => weight.powi(4),
        }
    } else {
        let ndot = (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]).max(0.);
        if ndot < 0.75 {
            return 0.;
        }
        let n8 = ndot.powi(8);
        (n8 * n8) * n8
    }
}

/// Final low-sample pass on a planar penumbra. A square kernel either
/// smears the ramp or rejects most of its taps. Use symmetric pairs along
/// the isophote instead. None selects the ordinary broad pass.
fn smooth_penumbra<const DEPTH: bool>(buffers: &Planes<'_>, src: &[[f32; 3]], x: usize, y: usize) -> Option<[f32; 3]> {
    let w = buffers.width as usize;
    if x < 16 || y < 16 || x + 16 >= w || y + 16 >= buffers.height as usize {
        return None;
    }
    let i = y * w + x;
    let center = src[i];
    let lum = luminance(center);
    let n = buffers.normal[i];
    if lum > 1.5 || distance2(n, [0.; 3]) < 0.98 {
        return None;
    }
    let same = |j: usize| {
        distance2(n, buffers.normal[j]) < 0.0004
            && distance2(buffers.albedo[i], buffers.albedo[j]) < 0.0004
            && (!DEPTH || (buffers.depth[j] - buffers.depth[i]).abs() < 0.05 * buffers.depth[i].max(0.05))
    };
    // Estimate orientation over more than one residual noise patch.
    let cross = [i - 6, i + 6, i - 6 * w, i + 6 * w];
    if !cross.iter().all(|&j| same(j)) {
        return None;
    }
    let [l, r, t, b] = cross.map(|j| luminance(src[j]));
    let (gx, gy) = (r - l, b - t);
    let g2 = gx * gx + gy * gy;
    let scale2 = lum * lum + 0.01;
    if g2 < 0.01 * scale2 {
        return None;
    }
    let g = g2.sqrt();
    // Preserve sharp steps, highlights and tightly curved transitions.
    if g2 > 2.25 * scale2 || (l + r - 2. * lum).abs().max((t + b - 2. * lum).abs()) > 0.8 * g {
        return Some(center);
    }
    let (tx, ty) = (gy / g, -gx / g);
    // Gaussian sigma 8 px. Stop both rays together at the first break
    // in the guides or colour, including single-pixel lines.
    let mut sum = center;
    let mut total = 1.;
    let tol = 0.25 * scale2;
    for (k, spatial) in [
        0.992, 0.969, 0.932, 0.882, 0.823, 0.755, 0.682, 0.607, 0.531, 0.458, 0.389, 0.325, 0.267, 0.216, 0.172, 0.135,
    ]
    .into_iter()
    .enumerate()
    {
        let d = (k + 1) as f32;
        let offset = (tx * d).round() as isize + (ty * d).round() as isize * w as isize;
        let (a, b) = ((i as isize - offset) as usize, (i as isize + offset) as usize);
        if !same(a) || !same(b) {
            break;
        }
        let diff = distance2(center, src[a]).max(distance2(center, src[b]));
        if diff > tol {
            break;
        }
        let weight = spatial * (tol / (tol + diff)).powi(2);
        for (ch, s) in sum.iter_mut().enumerate() {
            *s += weight * (src[a][ch] + src[b][ch]);
        }
        total += 2. * weight;
    }
    Some(sum.map(|s| s / total))
}

fn filter<const NORMAL: bool, const ALBEDO: bool, const DEPTH: bool, const GUIDED: bool>(
    buffers: &Planes<'_>,
    mut ping: Vec<[f32; 3]>,
    geometry: &[u8],
    num_passes: usize,
    spp: u32,
) -> Vec<[f32; 3]> {
    let (w, h) = (buffers.width as usize, buffers.height as usize);

    let mut pong = vec![[0.0f32; 3]; ping.len()];

    // B3-spline 5-tap separable kernel weights
    const KERNEL: [f32; 5] = [1.0 / 16.0, 1.0 / 4.0, 3.0 / 8.0, 1.0 / 4.0, 1.0 / 16.0];

    for pass in 0..num_passes {
        let step = 1i32 << pass;
        // Progressively tighten color-stopping sigma on coarser scales to avoid smearing contrast
        let sigma_c = 1.45f32 / (1.0 + 0.55 * pass as f32);
        let inv_sigma_c2 = 1.0 / (sigma_c * sigma_c);
        // Narrow color tolerance as the variance of the mean falls.
        // The coarser passes operate on cleaner input. Fall off faster
        // than 1/spp as the neighborhood signal becomes more reliable.
        let guided_sigma2 = if GUIDED {
            let s = spp as f32;
            [170., 11.25, 3., 0.8][pass] / ((s + [0., 3., 10., 10.][pass]) * (s + 2.).sqrt())
        } else {
            0.
        };
        let sigma_a = if GUIDED {
            [0.40f32, 0.25, 0.16, 0.05][pass]
        } else {
            0.28
        };
        let inv_sigma_a2 = 1.0 / (sigma_a * sigma_a);
        // Keep the depth tolerance of the third guided scale. Doubling
        // the spatial footprint must not mix a distant background into a
        // foreground sample with the same normal and paint.
        let depth_step = if GUIDED { step.min(4) } else { step };
        let sigma_z = 0.08f32 * (depth_step as f32).sqrt();

        let src = &ping;
        // Neighbors are clamped independently at the image boundaries.
        // Reuse horizontal indices across rows and row offsets across columns.
        let columns: Vec<_> = (0..w).map(|x| taps(x, step, w)).collect();

        pong.par_chunks_mut(w).enumerate().for_each(|(y, out_row)| {
            let rows = taps(y, step, h).map(|sy| sy * w);
            for x in 0..w {
                let x_taps = &columns[x];
                let idx = y * w + x;
                let c0 = src[idx];

                if NORMAL && geometry[idx] == 0 {
                    out_row[x] = c0;
                    continue;
                }
                if GUIDED && pass == 3 {
                    if let Some(c) = smooth_penumbra::<DEPTH>(buffers, src, x, y) {
                        out_row[x] = c;
                        continue;
                    }
                }
                let n0 = if NORMAL { buffers.normal[idx] } else { [0.0, 0.0, 0.0] };
                let z0 = if DEPTH { buffers.depth[idx] } else { 0.0 };
                let a0 = if ALBEDO { buffers.albedo[idx] } else { [1.0, 1.0, 1.0] };

                let guided_sigma2 = if GUIDED && pass < 3 {
                    let noise = (geometry[idx] - 1) as f32;
                    let local = 0.6 + noise * (2.6 / 254.);
                    // In sparse indirect light and penumbrae, a zero-hit
                    // sample otherwise rejects its lit neighbours. Open
                    // the range kernel only at the two finest scales,
                    // concentrating the extra weight on high variance.
                    if spp <= PREVIEW_GUIDED_MAX_SPP && pass < 2 {
                        guided_sigma2 * local * (1. + 2. * (noise / 254.).powi(2))
                    } else {
                        guided_sigma2 * local
                    }
                } else {
                    // Original pixel variance no longer describes the
                    // residual at stride eight. Use a narrow fixed gate.
                    guided_sigma2
                };
                let lum0 = luminance(c0);
                let lum_scale = 1.0 / (0.15 + lum0 * lum0);

                let mut sum = [0.0f32; 3];
                let mut w_sum = 0.0f32;

                for (ky, &row_off) in rows.iter().enumerate() {
                    for (kx, &sx) in x_taps.iter().enumerate() {
                        let sidx = row_off + sx;
                        let mut k_weight = KERNEL[ky] * KERNEL[kx];
                        if kx == 2 && ky == 2 {
                            sum[0] += c0[0] * k_weight;
                            sum[1] += c0[1] * k_weight;
                            sum[2] += c0[2] * k_weight;
                            w_sum += k_weight;
                            continue;
                        }

                        if NORMAL {
                            if geometry[sidx] == 0 {
                                continue;
                            }
                            let n1 = buffers.normal[sidx];
                            let w_n = normal_weight::<GUIDED>(n0, n1, pass);
                            if w_n == 0.0 {
                                continue;
                            }

                            let w_z = if DEPTH {
                                let z1 = buffers.depth[sidx];
                                let dz = (z0 - z1).abs() / (sigma_z * z0.max(0.05) + 1e-4);
                                (-dz * dz).exp()
                            } else {
                                1.0
                            };

                            let w_a = if ALBEDO {
                                let a1 = buffers.albedo[sidx];
                                let d2 = distance2(a0, a1);
                                if d2 == 0. {
                                    1.
                                } else if GUIDED {
                                    (1.0 / (1.0 + d2 * inv_sigma_a2 * 0.25)).powi(4)
                                } else {
                                    (-d2 * inv_sigma_a2).exp()
                                }
                            } else {
                                1.0
                            };

                            k_weight = k_weight * w_n * w_z * w_a;
                        }
                        let c1 = src[sidx];
                        let dist_c2 = distance2(c0, c1);
                        let w_c = if GUIDED {
                            // Symmetric tolerance lets a dark, undersampled
                            // center borrow light from a brighter neighbor.
                            let lum1 = luminance(c1);
                            let mean = (lum0 + lum1) * 0.5;
                            // Blend the squared arithmetic and geometric
                            // means so a bright reflection alone cannot
                            // open the full tolerance in a nearby shadow.
                            let tol = (0.04 + mean * mean + lum0 * lum1) * guided_sigma2;
                            (tol / (tol + dist_c2)).powi(2)
                        } else {
                            (-(dist_c2 * lum_scale) * inv_sigma_c2).exp()
                        };
                        let weight = k_weight * w_c;
                        sum[0] += c1[0] * weight;
                        sum[1] += c1[1] * weight;
                        sum[2] += c1[2] * weight;
                        w_sum += weight;
                    }
                }

                if w_sum > 1e-7 {
                    let inv = 1.0 / w_sum;
                    out_row[x] = [sum[0] * inv, sum[1] * inv, sum[2] * inv];
                } else {
                    out_row[x] = c0;
                }
            }
        });

        std::mem::swap(&mut ping, &mut pong);
    }

    ping
}

#[inline]
fn taps(center: usize, step: i32, size: usize) -> [usize; 5] {
    [-2, -1, 0, 1, 2].map(|k| (center as i32 + k * step).clamp(0, size as i32 - 1) as usize)
}

#[inline]
fn positive(c: [f32; 3]) -> [f32; 3] {
    c.map(|v| if v.is_finite() && v > 0. { v } else { 0. })
}

/// Only a bright interior pixel can trigger the 3x3 firefly clamp.
/// Read neighbors on demand, preserving the original summation order.
fn sanitize_and_despike(color: &[[f32; 3]], w: usize, h: usize) -> Vec<[f32; 3]> {
    let mut out = vec![[0.; 3]; color.len()];
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (x, dst) in row.iter_mut().enumerate() {
            let idx = y * w + x;
            let c = positive(color[idx]);
            *dst = c;
            let lum_c = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
            if lum_c <= 2.5 || x == 0 || y == 0 || x + 1 == w || y + 1 == h {
                continue;
            }
            let mut peak = [0.0f32; 3];
            let mut sum = [0.0f32; 3];
            for j in [
                idx - w - 1,
                idx - w,
                idx - w + 1,
                idx - 1,
                idx + 1,
                idx + w - 1,
                idx + w,
                idx + w + 1,
            ] {
                let nc = positive(color[j]);
                for i in 0..3 {
                    peak[i] = peak[i].max(nc[i]);
                    sum[i] += nc[i];
                }
            }
            let cap: [f32; 3] = std::array::from_fn(|i| (peak[i] * 1.6 + sum[i] * 0.125 * 0.5).max(0.2));
            let lum_cap = 0.2126 * cap[0] + 0.7152 * cap[1] + 0.0722 * cap[2];
            if lum_c > lum_cap * 1.8 {
                let scale = lum_cap / lum_c;
                *dst = [c[0] * scale, c[1] * scale, c[2] * scale];
            }
        }
    });
    out
}

/// OIDN 2.5's autoexposure of a linear HDR image (the measurement `metal_nn.metal` `ae_bins` / `ae_reduce` make
/// on the GPU): the mean luminance of each of the `ceil(w / 16) x ceil(h / 16)` bins, then
/// `0.18 / 2^(mean log2 of the bins brighter than 1e-8)`. OIDN applies it internally without reporting it; region
/// renders (`crate::region`) need the full frame's value to denoise a part of it the same way.
pub(crate) fn oidn_autoexposure(w: usize, h: usize, color: &[[f32; 3]]) -> f32 {
    if w == 0 || h == 0 || color.len() < w * h {
        return 1.0;
    }
    let (nbw, nbh) = (w.div_ceil(16), h.div_ceil(16));
    // Bins in parallel, their sum in order (the same value on every run).
    let bins: Vec<(f64, usize)> = (0..nbw * nbh)
        .into_par_iter()
        .map(|b| {
            let (gx, gy) = (b % nbw, b / nbw);
            let (y0, y1) = (gy * h / nbh, (gy + 1) * h / nbh);
            let (x0, x1) = (gx * w / nbw, (gx + 1) * w / nbw);
            let mut l = 0.0f32;
            for y in y0..y1 {
                for c in &color[y * w + x0..y * w + x1] {
                    let s = c.map(|v| if v.is_finite() { v.max(0.0) } else { 0.0 });
                    l += 0.212671 * s[0] + 0.715160 * s[1] + 0.072169 * s[2];
                }
            }
            let l = l / ((y1 - y0) * (x1 - x0)) as f32;
            if l > 1e-8 {
                (l.log2() as f64, 1usize)
            } else {
                (0.0, 0)
            }
        })
        .collect();
    let (sum, count) = bins.iter().fold((0.0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
    if count > 0 {
        0.18 / (sum / count as f64).exp2() as f32
    } else {
        1.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image(w: u32, h: u32) -> DenoiseBuffers {
        let n = (w * h) as usize;
        DenoiseBuffers {
            width: w,
            height: h,
            color: vec![[0.25, 0.5, 1.]; n],
            albedo: vec![[0.4, 0.6, 0.8]; n],
            normal: vec![[0., 0., 1.]; n],
            depth: vec![],
        }
    }

    #[test]
    fn noise_estimate_rejects_linear_ramps_and_keeps_background_excluded() {
        let mut mask = vec![1; 49];
        mask[24] = 0;
        let ramp = (0..49)
            .map(|i| [(i % 7 + 2 * (i / 7)) as f32 * 0.0625; 3])
            .collect::<Vec<_>>();
        let clean = mask.clone();
        estimate_noise(&ramp, &mut mask, 7, 7, 4);
        assert_eq!(mask, clean);
        let noisy = (0..49).map(|i| [(i % 2) as f32; 3]).collect::<Vec<_>>();
        estimate_noise(&noisy, &mut mask, 7, 7, 4);
        assert_eq!(mask[24], 0);
        assert_eq!(mask[0], 1);
        assert!(mask[25] > 128);
        let low = mask[25];
        estimate_noise(&noisy, &mut mask, 7, 7, 32);
        assert!(mask[25] > low);
        assert_eq!(mask[24], 0);
    }

    #[test]
    fn guided_filter_keeps_constant_colours_and_isolates_disjoint_normals() {
        let mut b = image(35, 21);
        for y in 0..21 {
            for x in 0..17 {
                b.color[y * 35 + x] = [0.06, 0.1, 0.02];
                b.normal[y * 35 + x] = [0., 0., -1.];
            }
        }
        for spp in [1, 8, 32, 4096] {
            let filtered = denoise_guided(&b, spp);
            for (observed, original) in filtered.iter().zip(&b.color) {
                assert!(distance2(*observed, *original) < 1e-10);
            }
        }
    }

    #[test]
    fn guided_preview_lifts_a_single_dark_sample_without_crossing_creases_or_sky() {
        let mut b = image(9, 9);
        b.albedo.fill([1.; 3]);
        b.color.fill([1.; 3]);
        b.color[40] = [0.; 3];
        let low = denoise_guided(&b, 1);
        assert!(low[40][0] > 0.7);
        assert!(denoise_guided(&b, 1024)[40][0] < low[40][0]);
        assert_eq!(low, denoise_guided(&b, 0));
        for n in [[0.; 3], [0., 0., -1.]] {
            b.normal[40] = n;
            assert_eq!(denoise_guided(&b, 1)[40], [0.; 3]);
        }
        b.normal.fill([0., 0., 0.4]);
        assert!(denoise_guided(&b, 1)[40][0] > 0.7);
        b.depth = vec![1.; 81];
        b.depth[40] = 9.;
        // Depth is a continuous Gaussian weight with a small nonzero tail.
        assert!(denoise_guided(&b, 1)[40].iter().all(|v| v.abs() < 1e-12));
    }

    #[test]
    fn penumbra_follows_rotated_ramps_and_stops_at_one_pixel_lines() {
        let mut b = image(49, 49);
        let i = 24 * 49 + 24;
        // Without a measurable gradient, dispatch back to the ordinary filter.
        assert!(smooth_penumbra::<false>(&b.planes(), &b.color, 24, 24).is_none());
        // The 12 px baseline must exceed 10% of the centre luminance
        // even in the bright (0.8) outlier case below.
        for (dx, dy) in [(1, 0), (0, 1), (1, -1)] {
            for y in 0..49 {
                for x in 0..49 {
                    let u = dx * (x as i32 - 24) + dy * (y as i32 - 24);
                    b.color[y * 49 + x] = [0.45 + u as f32 * 0.008; 3];
                }
            }
            // Small residual at the centre of a smooth ramp.
            b.color[i] = [0.462; 3];
            let smooth = |b: &DenoiseBuffers| smooth_penumbra::<false>(&b.planes(), &b.color, 24, 24).unwrap();
            assert!((smooth(&b)[0] - 0.45).abs() < 0.002);
            let next = (i as i32 + dy - dx * 49) as usize;
            b.albedo[next] = [0.1; 3];
            assert_eq!(smooth(&b), b.color[i]);
            b.albedo[next] = b.albedo[i];
            b.color[i] = [0.8; 3];
            assert_eq!(smooth(&b), b.color[i]);
        }
    }

    #[test]
    fn guided_preview_smooths_sparse_light_and_preserves_contact_and_paint() {
        let mut b = image(128, 80);
        let mut rng = 13u32;
        // A wall with a sharp cast shadow. The dark side sees the
        // source once in eight rays on average. Keep one-pixel inlays.
        for i in 0..b.color.len() {
            let x = i % 128;
            let a = if x % 16 == 8 { 0.25 } else { 1. };
            b.albedo[i] = [a; 3];
            let mut lit = 0;
            for _ in 0..8 {
                rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                lit += u32::from((rng >> 29) < if x < 64 { 1 } else { 6 });
            }
            b.color[i] = [a * lit as f32 / 8.; 3];
        }
        let out = denoise_guided(&b, 8);
        let mut error = 0.;
        let mut wall_error = 0.;
        for y in 12..68 {
            let row = &out[y * 128..][..128];
            for x in 12..116 {
                let expected = if x < 64 { 0.125 } else { 0.75 };
                let residual = (row[x][0] / b.albedo[y * 128 + x][0] - expected).powi(2);
                error += residual;
                if !(60..=68).contains(&x) {
                    wall_error += residual;
                }
            }
            assert!(row[88][0] < row[89][0] * 0.4);
        }
        assert!((error / (56. * 104.)).sqrt() < 0.04);
        assert!((wall_error / (56. * 95.)).sqrt() < 0.015);

        // A 32 px margin must resolve identically to a full frame.
        let mut part = image(80, 80);
        for y in 0..80 {
            part.color[y * 80..][..80].copy_from_slice(&b.color[y * 128 + 24..][..80]);
            part.albedo[y * 80..][..80].copy_from_slice(&b.albedo[y * 128 + 24..][..80]);
        }
        let cropped = denoise_guided(&part, 8);
        for y in 0..80 {
            assert_eq!(&cropped[y * 80 + 32..][..16], &out[y * 128 + 56..][..16]);
        }
    }

    #[test]
    fn guided_preview_has_a_safe_fallback_for_partial_inputs() {
        for (w, h) in [(1, 1), (7, 1), (1, 7), (9, 9)] {
            let mut b = image(w, h);
            b.color[0] = [f32::NAN, -1., f32::INFINITY];
            assert!(denoise_guided(&b, 3).as_flattened().iter().all(|x| x.is_finite()));
            b.normal.pop();
            assert_eq!(denoise_guided(&b, 3), denoise_atrous(&b, 3));
            b.albedo.clear();
            assert_eq!(denoise_guided(&b, 3), denoise_atrous(&b, 3));
        }
    }

    #[test]
    fn repeated_border_taps_follow_the_original_kernel_positions() {
        for size in 1..=67 {
            for step in [1, 2, 4, 8, 16] {
                for center in 0..size {
                    for (k, &tap) in taps(center, step, size).iter().enumerate() {
                        let x = center as i64 + (k as i64 - 2) * step as i64;
                        assert_eq!(tap, x.clamp(0, size as i64 - 1) as usize);
                    }
                }
            }
        }
    }

    #[test]
    fn background_keeps_its_color_after_cleaning_isolated_highlights() {
        let mut b = image(5, 5);
        b.normal.fill([0.; 3]);
        b.color.fill([1.; 3]);
        b.color[0] = [f32::NAN, f32::INFINITY, -1.];
        b.color[4] = [12.; 3]; // edges have no complete neighborhood
        b.color[12] = [1000.; 3];
        b.color[22] = [2.5; 3];
        let c = denoise_atrous(&b, 5);
        assert_eq!(c[0], [0.; 3]);
        assert_eq!(c[4], [12.; 3]);
        assert!((c[12][0] - 2.1).abs() < 1e-5);
        assert_eq!(c[22], [2.5; 3]);
        assert_eq!(c, denoise_atrous(&b, 1));
    }

    #[test]
    fn normal_threshold_and_missing_planes_are_stable_on_thin_images() {
        for (w, h) in [(1, 1), (1, 8), (8, 1), (3, 5), (33, 9)] {
            let mut b = image(w, h);
            b.normal[0] = [0., 0., 0.5];
            b.color[0] = [1., 0.5, 0.25];
            let result = denoise_atrous(&b, 4);
            assert_eq!(result[0], b.color[0]);
            b.depth = vec![0.; b.color.len()];
            assert_eq!(result, denoise_atrous(&b, 4));
            b.depth.pop();
            assert_eq!(result, denoise_atrous(&b, 4));
            b.albedo.clear();
            b.normal.clear();
            let unguided = denoise_atrous(&b, 4);
            b.depth = vec![100.; b.color.len()];
            assert_eq!(unguided, denoise_atrous(&b, 4));
            assert!(unguided.as_flattened().iter().all(|v| v.is_finite()));
            b.color.pop();
            assert_eq!(denoise_atrous(&b, 4), b.color);
        }
    }
}
