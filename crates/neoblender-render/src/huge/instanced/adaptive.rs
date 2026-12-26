//! Uniform camera threshold and optional measured detail experiment.
use super::*;

pub(super) fn threshold() -> Result<Option<f32>> {
    let Ok(text) = std::env::var("NB_INSTANCED_NOISE") else {
        return Ok(None);
    };
    let value = text.parse::<f32>().map_err(|_| "invalid noise target")?;
    Ok(Some(value))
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
            // bright paths.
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
