use rayon::prelude::*;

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

/// Multi-pass Edge-Aware A-Trous Wavelet / Joint Bilateral Denoiser (step sizes 1, 2, 4, 8...).
///
/// Preserves sharp silhouette boundaries, normal creases, and albedo texture edges while
/// aggressively smoothing Monte Carlo illumination noise across smooth surfaces.
pub fn denoise_atrous(buffers: &DenoiseBuffers, passes: usize) -> Vec<[f32; 3]> {
    let w = buffers.width as usize;
    let h = buffers.height as usize;
    let total = buffers.color.len();
    if total == 0 || w.checked_mul(h) != Some(total) {
        return buffers.color.clone();
    }
    let num_passes = passes.clamp(1, 5);

    // The filtered pixels keep their primary albedo. Separate it from
    // lighting on surfaces while leaving the background untouched.
    let has_albedo = buffers.albedo.len() == total;
    let has_normal = buffers.normal.len() == total;
    let has_depth = buffers.depth.len() == total;
    let mut ping = sanitize_and_despike(&buffers.color, w, h);
    // Background classification is unchanged across passes. Cache it
    // once instead of evaluating every normal for every 5x5 neighborhood.
    let geometry: Vec<bool> = if has_normal {
        let mask: Vec<_> = buffers.normal.iter().copied().map(surface).collect();
        if !mask.iter().any(|&v| v) {
            return ping;
        }
        mask
    } else {
        Vec::new()
    };
    if has_albedo {
        ping.par_iter_mut()
            .zip(&buffers.albedo)
            .enumerate()
            .for_each(|(i, (c, a))| {
                if !has_normal || geometry[i] {
                    *c = [c[0] / a[0].max(0.08), c[1] / a[1].max(0.08), c[2] / a[2].max(0.08)];
                }
            });
    }
    // The plane layout is fixed for all taps and all passes. Depth and
    // albedo edge weights apply only when we also have a normal guide.
    ping = match (has_normal, has_albedo, has_depth) {
        (false, _, _) => filter::<false, false, false>(buffers, ping, &geometry, num_passes),
        (true, false, false) => filter::<true, false, false>(buffers, ping, &geometry, num_passes),
        (true, false, true) => filter::<true, false, true>(buffers, ping, &geometry, num_passes),
        (true, true, false) => filter::<true, true, false>(buffers, ping, &geometry, num_passes),
        (true, true, true) => filter::<true, true, true>(buffers, ping, &geometry, num_passes),
    };

    // Remodulate denoised illumination with crisp primary albedo
    if has_albedo {
        ping.par_iter_mut()
            .zip(buffers.albedo.par_iter())
            .enumerate()
            .for_each(|(i, (c, a))| {
                if !has_normal || geometry[i] {
                    c[0] *= a[0].max(0.08);
                    c[1] *= a[1].max(0.08);
                    c[2] *= a[2].max(0.08);
                }
            });
    }

    ping
}

fn filter<const NORMAL: bool, const ALBEDO: bool, const DEPTH: bool>(
    buffers: &DenoiseBuffers,
    mut ping: Vec<[f32; 3]>,
    geometry: &[bool],
    num_passes: usize,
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
        let inv_sigma_a2 = 1.0 / (0.28f32 * 0.28f32);
        let sigma_z = 0.08f32 * (step as f32).sqrt();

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

                if NORMAL && !geometry[idx] {
                    out_row[x] = c0;
                    continue;
                }
                let n0 = if NORMAL { buffers.normal[idx] } else { [0.0, 0.0, 0.0] };
                let z0 = if DEPTH { buffers.depth[idx] } else { 0.0 };
                let a0 = if ALBEDO { buffers.albedo[idx] } else { [1.0, 1.0, 1.0] };

                // Scale color tolerance relative to local luminance so highlights stay crisp
                let lum0 = 0.2126 * c0[0] + 0.7152 * c0[1] + 0.0722 * c0[2];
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
                            if !geometry[sidx] {
                                continue;
                            }
                            let n1 = buffers.normal[sidx];
                            let ndot = (n0[0] * n1[0] + n0[1] * n1[1] + n0[2] * n1[2]).max(0.0);
                            if ndot < 0.75 {
                                continue;
                            }
                            // cos^24 with the same repeated squaring used by powi.
                            let n2 = ndot * ndot;
                            let n4 = n2 * n2;
                            let n8 = n4 * n4;
                            let w_n = (n8 * n8) * n8;

                            let w_z = if DEPTH {
                                let z1 = buffers.depth[sidx];
                                let dz = (z0 - z1).abs() / (sigma_z * z0.max(0.05) + 1e-4);
                                (-dz * dz).exp()
                            } else {
                                1.0
                            };

                            let w_a = if ALBEDO {
                                let a1 = buffers.albedo[sidx];
                                let da0 = a0[0] - a1[0];
                                let da1 = a0[1] - a1[1];
                                let da2 = a0[2] - a1[2];
                                let d2 = da0 * da0 + da1 * da1 + da2 * da2;
                                if d2 == 0. {
                                    1.
                                } else {
                                    (-d2 * inv_sigma_a2).exp()
                                }
                            } else {
                                1.0
                            };

                            k_weight = k_weight * w_n * w_z * w_a;
                        }
                        let c1 = src[sidx];
                        let dc0 = c0[0] - c1[0];
                        let dc1 = c0[1] - c1[1];
                        let dc2 = c0[2] - c1[2];
                        let dist_c2 = (dc0 * dc0 + dc1 * dc1 + dc2 * dc2) * lum_scale;
                        let w_c = (-dist_c2 * inv_sigma_c2).exp();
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
fn surface(n: [f32; 3]) -> bool {
    n[0] * n[0] + n[1] * n[1] + n[2] * n[2] > 0.25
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
