//! Camera work allocation only. No reference, previous frame or scene metadata.
use super::*;

pub(super) fn threshold() -> Result<Option<f32>> {
    let Ok(text) = std::env::var("NB_INSTANCED_NOISE") else {
        return Ok(None);
    };
    let value = text.parse::<f32>().map_err(|_| "invalid noise target")?;
    if !value.is_finite() || !(1.0e-6..=1.0).contains(&value) {
        return Err("invalid noise target".into());
    }
    Ok(Some(value))
}

pub(super) fn tile_count(w: u32, h: u32) -> usize {
    (w.div_ceil(8) * h.div_ceil(8)) as usize
}

pub(super) fn pilot(group: u32) -> u32 {
    4u32.div_ceil(group) * group
}

pub(super) fn summarize(w: u32, h: u32, cap: u32, group: u32, budgets: &[u32]) -> Result<(u32, Value)> {
    let stride = w.div_ceil(8);
    if budgets.len() != tile_count(w, h) {
        return Err("invalid sample map size".into());
    }
    let mut histogram = vec![0u32; cap as usize + 1];
    let mut work = 0u64;
    let mut peak = 0;
    let mut least = cap;
    for (i, &n) in budgets.iter().enumerate() {
        if n < pilot(group).min(cap) || n > cap || n % group != 0 {
            return Err("uninitialized or invalid sample budget".into());
        }
        let x = i as u32 % stride;
        let y = i as u32 / stride;
        let area = (w - 8 * x).min(8) * (h - 8 * y).min(8);
        histogram[n as usize] += area;
        work += u64::from(n) * u64::from(area);
        peak = peak.max(n);
        least = least.min(n);
    }
    Ok((
        peak,
        json!({"min":least, "max":peak, "mean":work as f64 / f64::from(w*h), "histogram":histogram}),
    ))
}

/// Store a sparse tail in the existing full-frame path buffers. Each slot
/// owns one 8x8 tile and one sample group. Two contiguous lookup tables
/// translate in both directions without changing any sample identity.
/// Return the first packed sample and slot count, or an empty tail.
pub(super) fn pack_tail(w: u32, h: u32, group: u32, peak: u32, map: &mut [u32]) -> (u32, u32) {
    let n = tile_count(w, h);
    if w % 8 != 0 || h % 8 != 0 || peak <= pilot(group) + group || map.len() != n * 4 {
        return (peak, 0);
    }
    let (budget, lookup) = map.split_at_mut(n);
    let (starts, jobs) = lookup.split_at_mut(n);
    // Locate the earliest complete group whose remaining work fits in n
    // slots. A fully occupied film benefits from the regular dispatch.
    let (mut lo, mut hi) = (pilot(group) / group, peak / group - 1);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let work = budget
            .iter()
            .map(|&b| u64::from((b / group).saturating_sub(mid)))
            .sum::<u64>();
        if work <= n as u64 {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    let first = lo * group;
    if first + group == peak {
        return (peak, 0);
    }
    let mut slots = 0;
    for (tile, (&limit, start)) in budget.iter().zip(starts).enumerate() {
        *start = slots as u32;
        for sample in (first..limit).step_by(group as usize) {
            jobs[2 * slots] = tile as u32;
            jobs[2 * slots + 1] = sample;
            slots += 1;
        }
    }
    (first, slots as u32)
}

/// Blend a bounded part of the measured color back into the guided estimate.
/// OIDN has no per-pixel sample-count input. Give dense regions more trust,
/// but suppress outliers relative to local signal with one weight for RGB.
/// This acts on Combined only. The noisy film, guides and AO are read-only.
pub(super) fn retain_detail(width: usize, budgets: &[u32], noisy: &[[f32; 3]], clean: &mut [[f32; 3]]) {
    let stride = width.div_ceil(8);
    noisy
        .par_chunks_exact(width)
        .zip(clean.par_chunks_exact_mut(width))
        .enumerate()
        .for_each(|(y, (raw, row))| {
            let tile_row = &budgets[(y / 8) * stride..];
            for ((&n, input), output) in tile_row.iter().zip(raw.chunks(8)).zip(row.chunks_mut(8)) {
                // Smoothly approach a half blend. The two estimates are correlated,
                // so never replace the guided image with a high-sample raw tile.
                let confidence = n as f32 / (n as f32 + 32.);
                let trust = (confidence * confidence).min(0.5);
                for (measured, estimate) in input.iter().zip(output) {
                    let [r, g, b] = *estimate;
                    let (dr, dg, db) = (measured[0] - r, measured[1] - g, measured[2] - b);
                    let signal = r * r + g * g + b * b;
                    let residual = dr * dr + dg * dg + db * db;
                    if !signal.is_finite() || !residual.is_finite() {
                        continue;
                    }
                    let weight = trust * signal / (signal + residual + 1.0e-20);
                    *estimate = [r + weight * dr, g + weight * dg, b + weight * db];
                }
            }
        });
}

/// A radius-R box average with clamped coordinates. Horizontal sums use
/// f64 so that a bright path leaving the window doesn't spoil a dark row.
fn local_mean<const R: usize>(width: usize, src: &[[f32; 2]], dst: &mut [[f32; 2]], tmp: &mut [[f32; 2]]) {
    let len = (2 * R + 1) as f32;
    tmp.par_chunks_exact_mut(width)
        .zip(src.par_chunks_exact(width))
        .for_each(|(out, row)| {
            let mut sum = [0_f64; 2];
            for i in 0..=2 * R {
                let p = row[i.saturating_sub(R).min(width - 1)];
                sum[0] += p[0] as f64;
                sum[1] += p[1] as f64;
            }
            for (i, pixel) in out.iter_mut().enumerate() {
                *pixel = [sum[0] as f32 / len, sum[1] as f32 / len];
                let old = row[i.saturating_sub(R)];
                let new = row[(i + R + 1).min(width - 1)];
                sum[0] += new[0] as f64 - old[0] as f64;
                sum[1] += new[1] as f64 - old[1] as f64;
            }
        });
    let height = src.len() / width;
    dst.par_chunks_exact_mut(width).enumerate().for_each(|(y, row)| {
        row.fill([0.; 2]);
        for i in 0..=2 * R {
            let start = (y + i).saturating_sub(R).min(height - 1) * width;
            for (out, p) in row.iter_mut().zip(&tmp[start..start + width]) {
                out[0] += p[0] / len;
                out[1] += p[1] / len;
            }
        }
    });
}

fn light(v: [f32; 3]) -> f32 {
    (v[0].max(0.).sqrt() + v[1].max(0.).sqrt() + v[2].max(0.).sqrt()) / 3.
}

/// Restore only the part of the measured residual that locally agrees
/// with edges in the OIDN estimate. A uniform offset or independent noise
/// should not be treated as missing texture. Work in square-root light
/// and share a gain across RGB to avoid fitting chromatic speckle.
pub(super) fn restore(width: usize, raw: &[[f32; 3]], clean: &mut [[f32; 3]]) {
    let mut signal: Vec<_> = raw
        .par_iter()
        .zip(clean.par_iter())
        .map(|(&x, &y)| {
            let base = light(y);
            [base, (light(x) - base).min(2. * base)]
        })
        .collect();
    let mut band = vec![[0.; 2]; signal.len()];
    let mut scratch = vec![[0.; 2]; signal.len()];
    local_mean::<2>(width, &signal, &mut band, &mut scratch);
    signal.par_iter_mut().zip(&mut band).for_each(|(pair, avg)| {
        let h = pair[0] - avg[0];
        let error = pair[1] - avg[1];
        *avg = [pair[0], h];
        *pair = [h * error, h * h];
    });
    let mut moments = vec![[0.; 2]; signal.len()];
    local_mean::<5>(width, &signal, &mut moments, &mut scratch);
    clean
        .par_iter_mut()
        .zip(band)
        .zip(moments)
        .for_each(|((p, [s, h]), [cross, power])| {
            if cross <= 0. || power <= f32::EPSILON * s * s || s <= 0. {
                return;
            }
            let gain = (cross / power).clamp(0., 1.);
            // Do not reverse an edge or allow large excursions on isolated
            // bright paths. Fall back to the measured sample confidence below.
            let delta = (1.25 * gain * h).clamp(-0.4 * s, 0.4 * s);
            for c in p.iter_mut() {
                let value = (c.max(0.).sqrt() + delta).max(0.);
                *c = value * value;
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn detail_follows_actual_counts_including_partial_tiles() {
        let noisy = [[2., 1., 0.]; 81];
        let mut a = [[1., 0.5, 0.]; 81];
        let mut b = [[3., 1.5, 0.]; 81];
        retain_detail(9, &[4, 8, 32, 64], &noisy, &mut a);
        retain_detail(9, &[4, 8, 32, 64], &[[6., 3., 0.]; 81], &mut b);
        assert!(a[0][0] > 1. && a[0][0] < a[8][0] && a[8][0] < a[72][0] && a[72][0] < a[80][0]);
        for (x, y) in a.iter().zip(b) {
            assert_eq!(x[0], 2. * x[1]);
            assert!((3. * x[0] - y[0]).abs() < 1e-6);
        }
        let mut edge = [[1., 1., 1.]; 2];
        retain_detail(2, &[64], &[[1., 1., 1.], [1.0e6, 1., 1.]], &mut edge);
        assert_eq!(edge[0], [1., 1., 1.]);
        assert!(edge[1][0] < 1.00001);
    }

    #[test]
    fn packed_tail_matches_original_tile_and_sample_sequences() {
        for group in [1, 2, 4] {
            let mut map = [0; 32];
            map[..8].copy_from_slice(&[4, 4, 4, 8, 12, 16, 20, 32]);
            let (start, slots) = pack_tail(32, 16, group, 32, &mut map);
            assert!(start >= 4 && start + group < 32 && slots <= 8);
            assert!(
                map[..8]
                    .iter()
                    .map(|&v| v.saturating_sub(start - group) / group)
                    .sum::<u32>()
                    > 8
            );
            let mut seen = 0;
            for i in 0..8 {
                assert_eq!(map[8 + i], seen);
                for s in (start..map[i]).step_by(group as usize) {
                    let base = 16 + seen as usize * 2;
                    assert_eq!(&map[base..base + 2], &[i as u32, s]);
                    seen += 1;
                }
            }
            assert_eq!(seen, slots);
        }
        let mut dense = [48; 32];
        assert_eq!(pack_tail(32, 16, 4, 48, &mut dense), (48, 0));
        assert_eq!(pack_tail(31, 16, 4, 48, &mut dense), (48, 0));
        assert_eq!(pack_tail(32, 16, 4, 8, &mut dense), (8, 0));
    }

    #[test]
    fn partial_tiles_are_weighted_by_area() {
        let (peak, stats) = summarize(10, 9, 32, 4, &[4, 8, 12, 32]).unwrap();
        assert_eq!(peak, 32);
        assert_eq!(stats["histogram"][4], 64);
        assert_eq!(stats["histogram"][32], 2);
        assert_eq!(stats["mean"], 544.0 / 90.0);
        assert!(summarize(10, 9, 32, 4, &[4, 8, 12]).is_err());
        for n in [0, 2, 5, 36] {
            assert!(summarize(5, 5, 32, 4, &[n]).is_err());
        }
    }
    #[test]
    fn repeated_border_matches_small_and_partial_windows() {
        for (w, h) in [(1usize, 1usize), (2, 4), (11, 6), (17, 21)] {
            let data: Vec<_> = (0..w * h).map(|i| [(i % 13) as f32, (i % 7) as f32 - 3.0]).collect();
            let mut out = vec![[0.; 2]; w * h];
            local_mean::<5>(w, &data, &mut out, &mut vec![[0.; 2]; w * h]);
            for (i, filtered) in out.iter().enumerate() {
                let mut total = [0.; 2];
                for j in 0..11 {
                    for k in 0..11 {
                        let x = (i % w + k).saturating_sub(5).min(w - 1);
                        let y = (i / w + j).saturating_sub(5).min(h - 1);
                        let v = data[y * w + x];
                        total[0] += v[0];
                        total[1] += v[1];
                    }
                }
                for c in 0..2 {
                    assert!((filtered[c] - total[c] / 121.).abs() < 3.0e-6);
                }
            }
        }
    }

    #[test]
    fn restoration_requires_a_supported_signal() {
        let mut flat = vec![[1.; 3]; 17 * 9];
        let mut spike = flat.clone();
        spike[70] = [1.0e10; 3];
        restore(17, &spike, &mut flat);
        assert_eq!(flat, vec![[1.; 3]; 17 * 9]);
        let step: Vec<_> = (0..17 * 9).map(|i| [if i % 17 < 8 { 0.25 } else { 1. }; 3]).collect();
        let mut equal = step.clone();
        restore(17, &step, &mut equal);
        assert_eq!(equal, step);
        let mut inverse = step.clone();
        restore(17, &flat, &mut inverse);
        assert_eq!(inverse, step);
        let mut soft: Vec<_> = step.iter().map(|p| [0.5 * p[0] + 0.25; 3]).collect();
        let mut scaled: Vec<_> = soft.iter().map(|p| [4. * p[0]; 3]).collect();
        let brighter: Vec<_> = step.iter().map(|p| [4. * p[0]; 3]).collect();
        restore(17, &step, &mut soft);
        restore(17, &brighter, &mut scaled);
        assert!(soft[8][0] > 0.75 && soft[7][0] < 0.375);
        for (p, q) in soft.iter().zip(scaled) {
            assert_eq!(p[0], p[2]);
            assert!((4. * p[0] - q[0]).abs() < 2.0e-6);
        }
    }
}
