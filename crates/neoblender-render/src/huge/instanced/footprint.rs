//! Importance sample the sum of overlapping camera filters, once per film
//! cell. A path contributes to each pixel under its actual Blackman-Harris
//! footprint. No radiance, history, depth or neighbouring pixel estimates
//! enter the proposal.
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Default, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub(super) enum Filter {
    #[default]
    BlackmanHarris,
    Gaussian,
    Box,
}

impl Filter {
    /// Sample the project filter at the reference UI width 1.5. The camera
    /// shader scales the resulting offsets to the saved width. Gaussian has
    /// sigma = width / 4 and support out to six sigma on either side.
    pub(super) fn inverse(self) -> Vec<f32> {
        if self == Self::BlackmanHarris {
            return crate::pathtracer::filter_table().to_vec();
        }
        let radius = if self == Self::Box { 0.75 } else { 2.25 };
        let step = 2. * radius / N as f64;
        let mut cdf = vec![0.; N + 1];
        for i in 0..N {
            let x = (i as f64 + 0.5) * step - radius;
            let y = if self == Self::Box {
                1.
            } else {
                (-0.5 * (x / 0.375).powi(2)).exp()
            };
            cdf[i + 1] = cdf[i] + y;
        }
        let mut bin = 0;
        (0..1024)
            .map(|i| {
                let target = (i as f64 + 0.5) * cdf[N] / 1024.;
                while bin < N - 1 && cdf[bin + 1] < target {
                    bin += 1;
                }
                let t = (target - cdf[bin]) / (cdf[bin + 1] - cdf[bin]);
                ((bin as f64 + t) * step - radius) as f32
            })
            .collect()
    }
}

const N: usize = 4096;
const QUANTILES: usize = 2048;

fn kernel(x: f64, radius: f64) -> f64 {
    if x.abs() > radius {
        return 0.;
    }
    let a = std::f64::consts::PI * x / radius;
    (0.35875 + 0.48829 * a.cos() + 0.14128 * (2. * a).cos() + 0.01168 * (3. * a).cos()) / (2. * radius * 0.35875)
}

// In an interior unit cell q(x) = K(x+1)+K(x)+K(x-1) integrates to one.
// The leftmost cell includes the tail beyond the frame but has no left
// neighbour. Symmetry gives exactly the same unit mass. Mirror for right.
fn row(x: f64, radius: f64, left: bool) -> [f64; 3] {
    [
        if left { 0. } else { kernel(x + 1., radius) },
        kernel(x, radius),
        kernel(x - 1., radius),
    ]
}

pub(super) fn table(radius: f32) -> Vec<[f32; 4]> {
    assert!((0.5..=1.5).contains(&radius));
    let r = f64::from(radius);
    let mut values = Vec::with_capacity(2 * QUANTILES);
    for left in [false, true] {
        let start = if left { -r } else { -0.5 };
        let dx = (0.5 - start) / N as f64;
        let mut cdf = vec![0.; N + 1];
        for i in 0..N {
            let x = start + dx * (i as f64 + 0.5);
            cdf[i + 1] = cdf[i] + dx * row(x, r, left).iter().sum::<f64>();
        }
        let mut j = 0;
        for i in 0..QUANTILES {
            let u = (i as f64 + 0.5) * cdf[N] / QUANTILES as f64;
            while j + 1 < N && cdf[j + 1] < u {
                j += 1;
            }
            let x = start + dx * (j as f64 + (u - cdf[j]) / (cdf[j + 1] - cdf[j]));
            let [a, b, c] = row(x, r, left);
            let sum = a + b + c;
            values.push([x as f32, (a / sum) as f32, (b / sum) as f32, (c / sum) as f32]);
        }
    }
    values
}

/// One proposal per pixel cell. At most five Gaussian filters overlap.
/// The outermost cells also own the tail outside the film. Each sample
/// carries inverse proposal density for the exact camera-domain integral.
pub(super) fn gaussian(width: f32) -> Vec<[f32; 4]> {
    let sigma = f64::from(width) * 0.25;
    let bound = 6. * sigma;
    let mut result = Vec::with_capacity(3 * QUANTILES);
    for cell in 0..3 {
        let begin = if cell == 0 { -bound } else { -0.5 };
        let dx = (0.5 - begin) / N as f64;
        let proposal = |x: f64| -> f64 {
            (-cell..=2)
                .map(|offset| {
                    let z = (x - f64::from(offset)) / sigma;
                    if z.abs() > 6. {
                        0.
                    } else {
                        (-0.5 * z * z).exp()
                    }
                })
                .sum()
        };
        let mut cdf = vec![0.; N + 1];
        for i in 0..N {
            cdf[i + 1] = cdf[i] + dx * proposal(begin + (i as f64 + 0.5) * dx);
        }
        let mut bin = 0;
        for i in 0..QUANTILES {
            let t = (i as f64 + 0.5) * cdf[N] / QUANTILES as f64;
            while bin + 1 < N && cdf[bin + 1] < t {
                bin += 1;
            }
            let x = begin + (bin as f64 + (t - cdf[bin]) / (cdf[bin + 1] - cdf[bin])) * dx;
            result.push([x as f32, (cdf[N] / proposal(x)) as f32, 0., 0.]);
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn project_filters_keep_their_bandwidth() {
        for (kind, sigma) in [(Filter::Box, 1.5 / 12f32.sqrt()), (Filter::Gaussian, 0.375)] {
            let offsets = kind.inverse();
            assert_eq!(offsets.len(), 1024);
            assert!(offsets.windows(2).all(|pair| pair[0] < pair[1]));
            let variance = offsets.iter().map(|x| x * x).sum::<f32>() / 1024.;
            assert!(offsets.iter().sum::<f32>().abs() < 0.001);
            assert!((variance.sqrt() - sigma).abs() < 0.001);
        }
    }

    #[test]
    fn gaussian_proposal_preserves_six_sigma_support() {
        let t = gaussian(1.5);
        for dst in 0..9_i32 {
            let (mut mass, mut centroid, mut second) = (0.0, 0.0, 0.0);
            for src in (dst - 2).max(0)..=(dst + 2).min(8) {
                let start = src.min(8 - src).min(2) as usize * QUANTILES;
                for a in &t[start..start + QUANTILES] {
                    let x = (src - dst) as f64 + f64::from(a[0]) * if src >= 7 { -1. } else { 1. };
                    if x.abs() <= 2.25 {
                        let w = f64::from(a[1]) * (-0.5 * (x / 0.375).powi(2)).exp() / QUANTILES as f64;
                        mass += w;
                        centroid += w * x;
                        second += w * x * x;
                    }
                }
            }
            assert!((mass - 0.375 * std::f64::consts::TAU.sqrt()).abs() < 0.001);
            assert!(centroid.abs() < 0.001);
            assert!((second / mass - 0.375 * 0.375).abs() < 0.001);
        }
    }

    #[test]
    fn same_energy_centroid_and_bandwidth_at_frame_edges() {
        for radius in [0.5, 0.85, 1.0, 1.3, 1.5] {
            let t = table(radius);
            let r = radius as f64;
            let variance: f64 = (0..N)
                .map(|i| {
                    let x = (2. * (i as f64 + 0.5) / N as f64 - 1.) * r;
                    x * x * kernel(x, r) * 2. * r / N as f64
                })
                .sum();
            for width in [2_i32, 3, 9] {
                for dst in 0..width {
                    let (mut mass, mut first, mut second) = (0., 0., 0.);
                    for src in (dst - 1).max(0)..=(dst + 1).min(width - 1) {
                        let sign = if src + 1 == width { -1 } else { 1 };
                        let shift = usize::from(src == 0 || src + 1 == width) * QUANTILES;
                        for v in &t[shift..shift + QUANTILES] {
                            let x = (src - dst) as f64 + f64::from(v[0]) * sign as f64;
                            let w = f64::from(v[(2 + sign * (dst - src)) as usize]) / QUANTILES as f64;
                            mass += w;
                            first += w * x;
                            second += w * x * x;
                        }
                    }
                    assert!((mass - 1.).abs() < 0.00002, "{mass}");
                    assert!(first.abs() < 0.0001, "{first}");
                    assert!((second - variance).abs() < 0.0002, "{second} {variance}");
                }
            }
        }
    }
}
