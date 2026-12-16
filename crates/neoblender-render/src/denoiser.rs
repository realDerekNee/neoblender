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
    let total = w * h;
    if total == 0 || buffers.color.len() != total {
        return buffers.color.clone();
    }
    let num_passes = passes.clamp(1, 5);

    // Pre-sanitize HDR input against NaNs/Infs and extreme single-pixel fireflies (3x3 median spike clamp)
    let clean = sanitize_and_despike(&buffers.color, w, h);

    let has_albedo = buffers.albedo.len() == total;
    let has_normal = buffers.normal.len() == total;
    let has_depth = buffers.depth.len() == total;

    // Albedo demodulation: separate high-frequency procedural surface texture from smooth illumination
    // so wood grain, marble veins, checkerboards, and brushed metal stay 100% razor-sharp!
    let mut ping: Vec<[f32; 3]> = if has_albedo {
        clean
            .par_iter()
            .zip(buffers.albedo.par_iter())
            .enumerate()
            .map(|(i, (c, a))| {
                let is_geo = !has_normal
                    || (buffers.normal[i][0] * buffers.normal[i][0]
                        + buffers.normal[i][1] * buffers.normal[i][1]
                        + buffers.normal[i][2] * buffers.normal[i][2])
                        > 0.25;
                if is_geo {
                    [c[0] / a[0].max(0.08), c[1] / a[1].max(0.08), c[2] / a[2].max(0.08)]
                } else {
                    *c
                }
            })
            .collect()
    } else {
        clean
    };
    let mut pong = vec![[0.0f32; 3]; total];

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

        pong.par_chunks_mut(w).enumerate().for_each(|(y, out_row)| {
            let yi = y as i32;
            for x in 0..w {
                let xi = x as i32;
                let idx = y * w + x;
                let c0 = src[idx];

                let n0 = if has_normal {
                    buffers.normal[idx]
                } else {
                    [0.0, 0.0, 0.0]
                };
                let z0 = if has_depth { buffers.depth[idx] } else { 0.0 };
                let a0 = if has_albedo {
                    buffers.albedo[idx]
                } else {
                    [1.0, 1.0, 1.0]
                };
                let is_geo0 = has_normal && (n0[0] * n0[0] + n0[1] * n0[1] + n0[2] * n0[2]) > 0.25;

                // Keep analytical background/sky pixels crisp without blurring across geometry
                if !is_geo0 && has_normal {
                    out_row[x] = c0;
                    continue;
                }

                // Scale color tolerance relative to local luminance so highlights stay crisp
                let lum0 = 0.2126 * c0[0] + 0.7152 * c0[1] + 0.0722 * c0[2];
                let lum_scale = 1.0 / (0.15 + lum0 * lum0);

                let mut sum = [0.0f32; 3];
                let mut w_sum = 0.0f32;

                for ky in -2..=2i32 {
                    let sy = (yi + ky * step).clamp(0, h as i32 - 1) as usize;
                    let wy = KERNEL[(ky + 2) as usize];
                    let row_off = sy * w;
                    for kx in -2..=2i32 {
                        let sx = (xi + kx * step).clamp(0, w as i32 - 1) as usize;
                        let sidx = row_off + sx;

                        let k_weight = wy * KERNEL[(kx + 2) as usize];
                        if kx == 0 && ky == 0 {
                            sum[0] += c0[0] * k_weight;
                            sum[1] += c0[1] * k_weight;
                            sum[2] += c0[2] * k_weight;
                            w_sum += k_weight;
                            continue;
                        }

                        if has_normal {
                            let n1 = buffers.normal[sidx];
                            let is_geo1 = (n1[0] * n1[0] + n1[1] * n1[1] + n1[2] * n1[2]) > 0.25;
                            if !is_geo1 {
                                continue;
                            }
                            let ndot = (n0[0] * n1[0] + n0[1] * n1[1] + n0[2] * n1[2]).max(0.0);
                            if ndot < 0.75 {
                                continue;
                            }
                            let w_n = ndot.powi(24);

                            let w_z = if has_depth {
                                let z1 = buffers.depth[sidx];
                                let dz = (z0 - z1).abs() / (sigma_z * z0.max(0.05) + 1e-4);
                                (-dz * dz).exp()
                            } else {
                                1.0
                            };

                            let w_a = if has_albedo {
                                let a1 = buffers.albedo[sidx];
                                let da0 = a0[0] - a1[0];
                                let da1 = a0[1] - a1[1];
                                let da2 = a0[2] - a1[2];
                                (-(da0 * da0 + da1 * da1 + da2 * da2) * inv_sigma_a2).exp()
                            } else {
                                1.0
                            };

                            let c1 = src[sidx];
                            let dc0 = c0[0] - c1[0];
                            let dc1 = c0[1] - c1[1];
                            let dc2 = c0[2] - c1[2];
                            let dist_c2 = (dc0 * dc0 + dc1 * dc1 + dc2 * dc2) * lum_scale;
                            let w_c = (-dist_c2 * inv_sigma_c2).exp();

                            let weight = k_weight * w_n * w_z * w_a * w_c;
                            sum[0] += c1[0] * weight;
                            sum[1] += c1[1] * weight;
                            sum[2] += c1[2] * weight;
                            w_sum += weight;
                        } else {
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

    // Remodulate denoised illumination with crisp primary albedo
    if has_albedo {
        ping.par_iter_mut()
            .zip(buffers.albedo.par_iter())
            .enumerate()
            .for_each(|(i, (c, a))| {
                let is_geo = !has_normal
                    || (buffers.normal[i][0] * buffers.normal[i][0]
                        + buffers.normal[i][1] * buffers.normal[i][1]
                        + buffers.normal[i][2] * buffers.normal[i][2])
                        > 0.25;
                if is_geo {
                    c[0] *= a[0].max(0.08);
                    c[1] *= a[1].max(0.08);
                    c[2] *= a[2].max(0.08);
                }
            });
    }

    ping
}

/// Remove NaNs/Infs and clamp isolated single-pixel Monte Carlo firefly spikes using 3x3 neighborhood bounds.
fn sanitize_and_despike(color: &[[f32; 3]], w: usize, h: usize) -> Vec<[f32; 3]> {
    let clean: Vec<[f32; 3]> = color
        .iter()
        .map(|c| {
            [
                if c[0].is_finite() && c[0] > 0.0 { c[0] } else { 0.0 },
                if c[1].is_finite() && c[1] > 0.0 { c[1] } else { 0.0 },
                if c[2].is_finite() && c[2] > 0.0 { c[2] } else { 0.0 },
            ]
        })
        .collect();

    if w < 3 || h < 3 {
        return clean;
    }

    let mut out = vec![[0.0f32; 3]; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            let idx = y * w + x;
            let c = clean[idx];
            if x == 0 || y == 0 || x + 1 == w || y + 1 == h {
                row[x] = c;
                continue;
            }
            let mut max_neighbor = [0.0f32; 3];
            let mut avg = [0.0f32; 3];
            for dy in -1..=1i32 {
                let ny = (y as i32 + dy) as usize;
                for dx in -1..=1i32 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let nx = (x as i32 + dx) as usize;
                    let nc = clean[ny * w + nx];
                    max_neighbor[0] = max_neighbor[0].max(nc[0]);
                    max_neighbor[1] = max_neighbor[1].max(nc[1]);
                    max_neighbor[2] = max_neighbor[2].max(nc[2]);
                    avg[0] += nc[0];
                    avg[1] += nc[1];
                    avg[2] += nc[2];
                }
            }
            let cap = [
                (max_neighbor[0] * 1.6 + avg[0] * 0.125 * 0.5).max(0.2),
                (max_neighbor[1] * 1.6 + avg[1] * 0.125 * 0.5).max(0.2),
                (max_neighbor[2] * 1.6 + avg[2] * 0.125 * 0.5).max(0.2),
            ];
            let lum_c = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
            let lum_cap = 0.2126 * cap[0] + 0.7152 * cap[1] + 0.0722 * cap[2];
            if lum_c > lum_cap * 1.8 && lum_c > 2.5 {
                let scale = lum_cap / lum_c.max(1e-6);
                row[x] = [c[0] * scale, c[1] * scale, c[2] * scale];
            } else {
                row[x] = c;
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
