//! Stage a complete line before writing any colour. Share a pair's guide
//! distances but retain directional kernels, denominators and sum order.
use super::{distance, luma, Filter, Rgb};

#[derive(Clone, Copy)]
struct Sample<'a> {
    color: Rgb,
    albedo: Rgb,
    normal: Rgb,
    lum: f32,
    weights: &'a [f32; 10],
    blend: f32,
    scale: f32,
    pending: [f32; 4],
}

#[inline(always)]
fn add(sum: &mut [f32; 4], color: Rgb, weight: f32) {
    sum[0] += weight * color[0];
    sum[1] += weight * color[1];
    sum[2] += weight * color[2];
    sum[3] += weight;
}

#[inline(always)]
fn guide(a: &Sample, b: &Sample) -> f32 {
    1024. * distance(a.albedo, b.albedo) + 36. * distance(a.normal, b.normal)
}

#[inline(always)]
fn weight(base: f32, guide: f32, center: &Sample, tap: &Sample) -> f32 {
    let lum = (center.lum - tap.lum) / (0.015 + center.lum + tap.lum);
    let scale = center.scale;
    let range = 1. + scale * (guide + 2.25 * lum * lum);
    base / (range * range)
}

pub(super) fn apply(filter: &Filter<'_>, color: &mut [Rgb], albedo: &[Rgb], normal: &[Rgb]) {
    let w = filter.width;
    let h = color.len() / w;
    let blank = Sample {
        color: [0.; 3],
        albedo: [0.; 3],
        normal: [0.; 3],
        lum: 0.,
        weights: &[0.; 10],
        blend: 0.,
        scale: 0.,
        pending: [0.; 4],
    };
    let mut scratch = vec![blank; w.max(h)];
    for (count, len, stride, step) in [(h, w, w, 1), (w, h, 1, w)] {
        let line = &mut scratch[..len];
        for k in 0..count {
            let base = k * stride;
            let mut reach = 0;
            for (p, sample) in line.iter_mut().enumerate() {
                let i = base + p * step;
                let kernel = &filter.kernels[filter.radius[i] as usize];
                reach = reach.max(kernel.reach);
                *sample = Sample {
                    color: color[i],
                    albedo: albedo[i],
                    normal: normal[i],
                    lum: luma(color[i]),
                    weights: &kernel.weights,
                    blend: kernel.blend,
                    scale: filter.precision * kernel.guide_scale,
                    pending: [0.; 4],
                };
            }
            for p in 0..len {
                let center = line[p];
                // Nonzero joint blend implies a positive reach in Kernel::new.
                if center.blend == 0. {
                    continue;
                }
                let mut sum = center.pending;
                // Preserve even a self tap's range computation for non-finite input.
                let a = weight(center.blend, guide(&center, &center), &center, &center);
                add(&mut sum, center.color, a);
                // Earlier centres have already supplied the preceding taps in order.
                // Weights are zero outside each individual kernel's reach.
                let start = p + 1;
                for (j, tap) in line[start..(start + reach).min(len)].iter_mut().enumerate() {
                    let d = j + 1;
                    let forward = center.weights[d] * tap.blend;
                    let reverse = tap.weights[d] * center.blend;
                    if tap.blend == 0. || (forward == 0. && reverse == 0.) {
                        continue;
                    }
                    let guide = guide(&center, tap);
                    if forward != 0. {
                        let a = weight(forward, guide, &center, tap);
                        add(&mut sum, tap.color, a);
                    }
                    if reverse != 0. {
                        let b = weight(reverse, guide, tap, &center);
                        add(&mut tap.pending, center.color, b);
                    }
                }
                let factor = center.blend / sum[3];
                let f = |c: usize| center.color[c] * (1. - center.blend) + sum[c] * factor;
                color[base + p * step] = [f(0), f(1), f(2)];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pathtracer::defocus::Kernel;

    #[test]
    fn paired_joint_matches_separate_taps_with_unequal_radii() {
        for (w, h) in [(1, 1), (3, 8), (17, 1), (2, 31), (63, 45)] {
            let len = w * h;
            let mut state = 271u32;
            let mut plane = || -> Vec<Rgb> {
                (0..len)
                    .map(|_| {
                        std::array::from_fn(|_| {
                            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                            state as f32 / u32::MAX as f32
                        })
                    })
                    .collect()
            };
            let radii: Vec<u8> = (0..len).map(|i| (i * 53) as u8).collect();
            let (color, mut albedo, mut normal) = (plane(), plane(), plane());
            for a in albedo.iter_mut().step_by(2) {
                *a = [0.33; 3];
            }
            for n in normal.iter_mut().step_by(3) {
                *n = [0.3, -0.1, 0.8];
            }
            for guided in [false, true] {
                for precision in [0.64, 1., 3., 25.] {
                    let filter = Filter {
                        width: w,
                        radius: &radii,
                        precision,
                        kernels: std::array::from_fn(|i| Kernel::joint(i, 1., guided)),
                    };
                    let mut old = color.clone();
                    let mut new = color.clone();
                    filter.apply::<true>(&mut old, &mut vec![[0.; 3]; len], &albedo, &normal);
                    apply(&filter, &mut new, &albedo, &normal);
                    for (i, (a, b)) in old.iter().zip(new).enumerate() {
                        assert_eq!(
                            a.map(f32::to_bits),
                            b.map(f32::to_bits),
                            "{w}x{h} index {i} precision {precision}, guided {guided}"
                        );
                    }
                }
            }
        }
    }
}
