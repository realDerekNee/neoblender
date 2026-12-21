/// An accurate prefilter can leave paired bright and dark ridges even
/// where adjacent high-SNR path means agree. Estimate only the component
/// shared by both halves of a line, excluding the pixel being corrected.
/// The neighbouring line must independently support the opposite sign.
/// Work identically along each axis. Never extrapolate outside the film.
pub(super) fn reduce_ringing(w: usize, raw: &[[f32; 3]], variance: &[f32], filtered: &mut [[f32; 3]]) {
    use rayon::prelude::*;
    assert!(w > 0 && raw.len() == filtered.len() && raw.len() == variance.len() && raw.len() % w == 0);
    let h = raw.len() / w;
    let lum = |p: &[f32; 3]| 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
    let data: Vec<_> = raw
        .iter()
        .zip(variance)
        .zip(filtered.iter())
        .map(|((p, &v), q)| {
            let (y, f) = (lum(p), lum(q));
            if f > 0. && v > 0. && y * y > 16. * v && y >= 0.5 * f && y <= 2. * f && y.is_finite() && f.is_finite()
            {
                [f, y - f, v]
            } else {
                [0.; 3]
            }
        })
        .collect();

    let line = |i: usize, stride: usize| {
        let [f, _, _] = data[i];
        if f == 0. {
            return None;
        }
        let mut sides = [0.; 2];
        let mut var = 0.;
        for k in 1..=4 {
            for (side, j) in [i - k * stride, i + k * stride].into_iter().enumerate() {
                let [fj, residual, v] = data[j];
                if (fj - f).abs() > 0.25 * f {
                    return None;
                }
                sides[side] += residual;
                var += v;
            }
        }
        let sum = sides[0] + sides[1];
        Some((sides, sum, sum * sum / var))
    };
    filtered.par_iter_mut().enumerate().for_each(|(i, rgb)| {
        let [f, delta, _] = data[i];
        if f == 0. || delta == 0. {
            return;
        }
        let (x, y) = (i % w, i / w);
        let mut best = 4.;
        let mut shift = 0.;
        for (along, len, step, across, depth, pitch) in [(x, w, 1, y, h, w), (y, h, w, x, w, 1)] {
            if along < 4 || along + 4 >= len {
                continue;
            }
            let Some(([a, b], sum, score)) = line(i, step) else {
                continue;
            };
            if !(score > best && score.is_finite() && a * delta > 0. && b * delta > 0.) {
                continue;
            }
            let opposite = |j| {
                line(j, step).is_some_and(|(_, other, confidence)| {
                    let gap = data[j][0] - f + (other - sum) * 0.125;
                    other * sum < 0. && confidence > 2.25 && gap.abs() < 0.15 * f
                })
            };
            if (across > 0 && opposite(i - pitch)) || (across + 1 < depth && opposite(i + pitch)) {
                best = score;
                let correction = 0.125 * sum * (1. - 2. / score);
                shift = correction.abs().min(delta.abs()).copysign(delta);
            }
        }
        if shift != 0. {
            let scale = 1. + shift / f;
            for c in rgb {
                *c *= scale;
            }
        }
    });
}

#[test]
fn paired_residuals_require_neighbours_on_both_sides() {
    let input = [[1.; 3]; 27];
    let mut ringing = [[1.; 3]; 27];
    ringing[..9].fill([1.2; 3]);
    ringing[9..18].fill([0.8; 3]);
    let mut corrected = ringing;
    reduce_ringing(9, &input, &[0.001; 27], &mut corrected);
    assert!(corrected[4][0] >= 1. && corrected[4][0] < 1.1);
    assert!(corrected[13][0] <= 1. && corrected[13][0] > 0.9);
    for i in (0..27).filter(|&i| !matches!(i, 4 | 13)) {
        assert_eq!(corrected[i], ringing[i]);
    }

    let rotate = |i: usize| (i % 3) * 9 + i / 3;
    let mut rotated = std::array::from_fn::<_, 27, _>(|i| ringing[rotate(i)]);
    reduce_ringing(3, &input, &[0.001; 27], &mut rotated);
    for i in 0..27 {
        assert_eq!(rotated[i], corrected[rotate(i)]);
    }
    for v in [0., 0.25, f32::NAN] {
        let mut copy = ringing;
        reduce_ringing(9, &input, &[v; 27], &mut copy);
        assert_eq!(copy, ringing);
    }
    ringing[9..18].fill([1.; 3]);
    let mut copy = ringing;
    reduce_ringing(9, &input, &[0.001; 27], &mut copy);
    assert_eq!(copy, ringing);
    // Width or height below the support radius must be a no-op.
    reduce_ringing(1, &input, &[0.001; 27], &mut copy);
    assert_eq!(copy, ringing);
}
