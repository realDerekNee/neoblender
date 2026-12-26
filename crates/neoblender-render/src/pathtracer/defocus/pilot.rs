//! The pilot uses the same support, weights and normalization for all three
//! planes. Keep the horizontal results together in a moving strip while
//! writing completed vertical rows back to the original planes.
use super::{Filter, Kernel, Rgb};

const RADIUS: usize = 5;
const ROWS: usize = 2 * RADIUS + 1;

#[derive(Clone, Copy, Default)]
struct Pixel {
    color: Rgb,
    albedo: Rgb,
    normal: Rgb,
    blend: f32,
}

#[inline(always)]
fn add(sum: &mut Rgb, weight: f32, c: Rgb) {
    sum[0] += weight * c[0];
    sum[1] += weight * c[1];
    sum[2] += weight * c[2];
}

#[inline(always)]
fn blur(kernel: &Kernel, pos: usize, len: usize, read: impl Fn(usize) -> Pixel) -> Pixel {
    let center = read(pos);
    if kernel.blend == 0. || kernel.reach == 0 {
        return center;
    }
    debug_assert!(kernel.reach <= RADIUS);
    let mut color = [0.; 3];
    let mut albedo = [0.; 3];
    let mut normal = [0.; 3];
    let mut total = 0.;
    for q in pos.saturating_sub(kernel.reach)..(pos + kernel.reach + 1).min(len) {
        let tap = read(q);
        let weight = kernel.weights[q.abs_diff(pos)] * tap.blend;
        if weight == 0. {
            continue;
        }
        add(&mut color, weight, tap.color);
        add(&mut albedo, weight, tap.albedo);
        add(&mut normal, weight, tap.normal);
        total += weight;
    }
    let factor = kernel.blend / total;
    // Spell out RGB to avoid a dynamic channel loop in size-optimized Wasm.
    let mix = |c: Rgb, sum: Rgb| -> Rgb {
        let f = |i: usize| c[i] * (1. - kernel.blend) + sum[i] * factor;
        [f(0), f(1), f(2)]
    };
    Pixel {
        color: mix(center.color, color),
        albedo: mix(center.albedo, albedo),
        normal: mix(center.normal, normal),
        blend: center.blend,
    }
}

pub(super) fn apply(filter: &Filter<'_>, color: &mut [Rgb], albedo: &mut [Rgb], normal: &mut [Rgb]) {
    let w = filter.width;
    let h = color.len() / w;
    let kernel = |i: usize| &filter.kernels[filter.radius[i] as usize];
    let mut rows = vec![Pixel::default(); h.min(ROWS) * w];
    let mut loaded = 0;
    for y in 0..h {
        // Horizontal reads only the original row. Load through y+5 before
        // changing y. Evicted rows are strictly above y-5 and never needed.
        while loaded < (y + RADIUS + 1).min(h) {
            let src = loaded * w;
            let dst = loaded % ROWS * w;
            let read = |x| Pixel {
                color: color[src + x],
                albedo: albedo[src + x],
                normal: normal[src + x],
                blend: kernel(src + x).blend,
            };
            for (x, out) in rows[dst..dst + w].iter_mut().enumerate() {
                *out = blur(kernel(src + x), x, w, read);
            }
            loaded += 1;
        }
        for x in 0..w {
            let i = y * w + x;
            let k = kernel(i);
            if k.blend == 0. || k.reach == 0 {
                // Both passes leave these three original values intact.
                continue;
            }
            let out = blur(k, y, h, |q| rows[q % ROWS * w + x]);
            color[i] = out.color;
            albedo[i] = out.albedo;
            normal[i] = out.normal;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fused_pilot_matches_three_full_plane_passes() {
        for (w, h) in [(1, 1), (2, 17), (23, 4), (11, 11), (43, 37)] {
            let len = w * h;
            let radius: Vec<u8> = (0..len).map(|i| (i * 73) as u8).collect();
            let mut seed = 123u32;
            let mut plane = || -> Vec<Rgb> {
                (0..len)
                    .map(|_| {
                        std::array::from_fn(|_| {
                            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                            seed as f32 / u32::MAX as f32 * 3. - 1.
                        })
                    })
                    .collect()
            };
            let inputs = [plane(), plane(), plane()];
            for noise in [0.2, 0.64, 1., 1.25] {
                let filter = Filter {
                    width: w,
                    radius: &radius,
                    precision: 1. / (noise * noise),
                    kernels: std::array::from_fn(|i| Kernel::new(i, noise, false)),
                };
                let mut expected = inputs.clone();
                let mut scratch = vec![[0.; 3]; len];
                for data in &mut expected {
                    filter.apply::<false>(data, &mut scratch, &[], &[]);
                }
                let [mut c, mut a, mut n] = inputs.clone();
                apply(&filter, &mut c, &mut a, &mut n);
                for (old, new) in expected.iter().zip([c, a, n]) {
                    for (i, (u, v)) in old.iter().zip(new).enumerate() {
                        assert_eq!(
                            u.map(f32::to_bits),
                            v.map(f32::to_bits),
                            "{w}x{h} index {i}, noise {noise}"
                        );
                    }
                }
            }
        }
    }
}
