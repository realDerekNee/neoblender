//! Importance sample the sum of overlapping camera filters, once per film
//! cell. A path contributes to each pixel under its actual Blackman-Harris
//! footprint. No radiance, history, depth or neighbouring pixel estimates
//! enter the proposal.
/// A complete SIMD group covers eight neighboring source cells, with four
/// independent samples per cell. Partial batches must use the uniform path.
pub(super) fn floor(spp: u32) -> Result<Option<u32>, String> {
    match std::env::var("NB_INSTANCED_MIN_SPP") {
        Err(std::env::VarError::NotPresent) => Ok(None),
        Ok(s) => match s.parse::<u32>() {
            Ok(n) if n > 0 && n < spp && n % 4 == 0 && spp % 4 == 0 => Ok(Some(n)),
            _ => Err("expected 0 < minimum < spp, both multiples of four".into()),
        },
        _ => Err("invalid NB_INSTANCED_MIN_SPP".into()),
    }
}

pub(super) fn directives(profile: bool, border: bool, floor: Option<u32>) -> Result<String, String> {
    let mut s = format!("#define NB_BORDER {}\n", u8::from(border));
    if let Some(low) = floor {
        if profile || border {
            return Err("coverage sampling requires a full frame".into());
        }
        s.push_str(&format!("#define NB_COVERAGE_FLOOR {low}u\n"));
    }
    Ok(s)
}

/// Read the first lane of each source cell after the last completed batch.
/// Its temporary Emit.w holds the signed budget, independent of the filtered
/// output. Do not modify any of the reconstructed film channels.
pub(super) fn count(src: &[u8], low: u32, high: u32) -> Result<u64, String> {
    use rayon::prelude::*;
    if src.is_empty() || src.len() % 48 != 0 {
        return Err("invalid source film".into());
    }
    src.par_chunks(48 * 16384)
        .map(|chunk| {
            let mut total = 0u64;
            for cell in chunk.chunks_exact(48) {
                let stored = f32::from_le_bytes(cell[28..32].try_into().unwrap());
                if stored != high as f32 && stored != -(low as f32) {
                    return Err("invalid final camera budget".to_string());
                }
                total += stored.abs() as u64;
            }
            Ok(total)
        })
        .try_reduce(|| 0, |a, b| Ok(a + b))
}

#[test]
fn film_counts_use_the_source_budget_and_detect_incomplete_passes() {
    let mut cells = [0u8; 48 * 2];
    cells[28..32].copy_from_slice(&16f32.to_le_bytes());
    cells[76..80].copy_from_slice(&(-8f32).to_le_bytes());
    assert_eq!(count(&cells, 8, 16).unwrap(), 24);
    cells[76..80].copy_from_slice(&8f32.to_le_bytes());
    assert!(count(&cells, 8, 16).is_err());
    assert!(count(&cells[..47], 8, 16).is_err());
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

#[cfg(test)]
mod tests {
    use super::*;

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
