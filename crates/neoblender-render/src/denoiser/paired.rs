//! Single-threaded guided resolve without depth. Each unclamped pixel
//! receives its first 12 taps from earlier centres in raster order, then
//! adds itself and its final 12 taps. Do not merge or reorder tap sums.
use super::{albedo_weight, distance2, illumination, luminance, normal_weight, taps, Planes, KERNEL};

type Rgb = [f32; 3];

#[derive(Clone, Copy, Default)]
struct Pixel {
    color: Rgb,
    normal: Rgb,
    albedo: Rgb,
    lum: f32,
    sigma2: f32,
    interior: bool,
    // RGB followed by total weight. A row is recycled only after its
    // final use as a source by a clamped border pixel.
    pending: [f32; 4],
}

#[inline(always)]
fn add(sum: &mut [f32; 4], c: Rgb, weight: f32) {
    sum[0] += c[0] * weight;
    sum[1] += c[1] * weight;
    sum[2] += c[2] * weight;
    sum[3] += weight;
}

#[inline(always)]
fn range(tolerance: f32, distance: f32) -> f32 {
    (tolerance / (tolerance + distance)).powi(2)
}

pub(super) struct Scale {
    pub(super) pass: usize,
    pub(super) sigma: f32,
    pub(super) inv_sigma_a2: f32,
}

impl Scale {
    pub(super) fn apply(self, buffers: &Planes<'_>, ping: &mut [Rgb], geometry: &[u8], columns: &[[usize; 5]]) {
        let Self {
            pass,
            sigma,
            inv_sigma_a2,
        } = self;
        let (w, h) = (buffers.width as usize, buffers.height as usize);
        let step = 1 << pass;
        let radius = 2 * step;
        let height = (2 * radius + 1).min(h);
        // The oldest source row is overwritten only once its last possible
        // use has passed. This strip replaces the second full HDR plane.
        let mut window = vec![Pixel::default(); height * w];
        let mut loaded = 0;
        for y in 0..h {
            while loaded < (y + radius + 1).min(h) {
                let row = loaded % height * w;
                let inside = loaded >= radius && loaded + radius < h;
                for (x, pixel) in window[row..row + w].iter_mut().enumerate() {
                    let i = loaded * w + x;
                    let color = ping[i];
                    let code = geometry[i];
                    *pixel = Pixel {
                        color,
                        normal: buffers.normal[i],
                        albedo: buffers.albedo[i],
                        lum: luminance(color),
                        sigma2: if code == 0 {
                            0.
                        } else {
                            sigma * (0.6 + (code - 1) as f32 * (2.6 / 254.))
                        },
                        interior: inside && x >= radius && x + radius < w,
                        pending: [0.; 4],
                    };
                }
                loaded += 1;
            }
            let rows = taps(y, step as i32, h).map(|sy| sy % height * w);
            for (x, out) in ping[y * w..(y + 1) * w].iter_mut().enumerate() {
                let center = window[rows[2] + x];
                if center.sigma2 == 0. {
                    *out = center.color;
                    continue;
                }
                let mut sum = center.pending;
                // A clamped target can repeat a neighbour in several kernel
                // slots. Evaluate all 25 directly, including repeated self
                // samples. Only the actual middle tap has no guide weights.
                let start = if center.interior { 2 } else { 0 };
                let xs = &columns[x];
                for ky in start..5 {
                    let first = if ky == 2 { start } else { 0 };
                    for kx in first..5 {
                        let kernel = KERNEL[ky] * KERNEL[kx];
                        if ky == 2 && kx == 2 {
                            add(&mut sum, center.color, kernel);
                            continue;
                        }
                        let other = &mut window[rows[ky] + xs[kx]];
                        if other.sigma2 == 0. {
                            continue;
                        }
                        let wn = normal_weight::<true>(center.normal, other.normal, pass);
                        if wn == 0. {
                            continue;
                        }
                        let wa = albedo_weight::<true>(distance2(center.albedo, other.albedo), inv_sigma_a2);
                        let weight = kernel * wn * wa;
                        let d2 = distance2(center.color, other.color);
                        let energy = illumination(center.lum, other.lum);
                        add(&mut sum, other.color, weight * range(energy * center.sigma2, d2));
                        // Distances, kernel and illumination are symmetric.
                        // The local variance estimate must remain directional.
                        if other.interior && (ky > 2 || (ky == 2 && kx > 2)) {
                            add(
                                &mut other.pending,
                                center.color,
                                weight * range(energy * other.sigma2, d2),
                            );
                        }
                    }
                }
                *out = if sum[3] > 1e-7 {
                    let inv = 1. / sum[3];
                    [sum[0] * inv, sum[1] * inv, sum[2] * inv]
                } else {
                    center.color
                };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::denoiser::DenoiseBuffers;

    #[test]
    fn paired_guided_matches_independent_taps_at_all_boundaries() {
        // Include shapes narrower than a stencil, exact fit, non-multiples
        // of the dilation, and enough scanlines to recycle every ring.
        for (w, h) in [(1, 1), (1, 33), (29, 2), (5, 5), (9, 9), (17, 17), (31, 38), (96, 55)] {
            let len = w * h;
            let mut seed = 123u32;
            let mut rand = || {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                seed as f32 / u32::MAX as f32
            };
            let ping: Vec<Rgb> = (0..len)
                .map(|i| {
                    if i % 13 == 1 {
                        [0.; 3]
                    } else {
                        [rand() * 5., rand(), rand()]
                    }
                })
                .collect();
            let buffers = DenoiseBuffers {
                width: w as u32,
                height: h as u32,
                color: ping.clone(),
                albedo: (0..len)
                    .map(|i| if i % 3 == 1 { [0.6; 3] } else { [rand(), rand(), rand()] })
                    .collect(),
                normal: (0..len)
                    .map(|i| match i % 23 {
                        1 => [0., 0., -1.],
                        2 => [0., 0., 1.],
                        _ => [rand() * 0.2, rand() * 0.5, 0.7 + rand() * 0.3],
                    })
                    .collect(),
                depth: Vec::new(),
            };
            let planes = buffers.planes();
            let mixed: Vec<_> = (0..len).map(|i| (i * 71) as u8).collect();
            for mask in [vec![1; len], mixed] {
                for spp in [1, 16, 97, u32::MAX] {
                    let expected =
                        super::super::filter::<true, true, false, true>(&planes, ping.clone(), &mask, 3, spp);
                    let mut got = ping.clone();
                    let s = spp as f32;
                    for pass in 0..3 {
                        let sigma = [170., 11.25, 3.][pass] / ((s + [0., 3., 10.][pass]) * (s + 2.).sqrt());
                        let sigma_a = [0.40f32, 0.25, 0.16][pass];
                        let inv_sigma_a2 = 1. / (sigma_a * sigma_a);
                        let columns: Vec<_> = (0..w).map(|x| taps(x, 1 << pass, w)).collect();
                        Scale {
                            pass,
                            sigma,
                            inv_sigma_a2,
                        }
                        .apply(&planes, &mut got, &mask, &columns);
                    }
                    for (i, (a, b)) in expected.iter().zip(&got).enumerate() {
                        assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits), "{w}x{h} pixel {i}, {spp} spp");
                    }
                }
            }
        }
    }
}
