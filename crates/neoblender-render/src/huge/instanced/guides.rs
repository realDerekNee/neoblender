//! Camera features are private to a denoising request. The compositor's
//! raw Emit, AO and Noisy Image streams keep their original layout.
use super::Result;

type Plane = Vec<[f32; 3]>;

pub(super) fn fold(samples: &[[f32; 6]], n: usize, spp: u32) -> Result<(Plane, Plane)> {
    if n == 0 || spp == 0 || samples.is_empty() || samples.len() % n != 0 || spp as usize % (samples.len() / n) != 0 {
        return Err("invalid camera guide lanes".into());
    }
    let mut albedo = vec![[0.; 3]; n];
    let mut normal = vec![[0.; 3]; n];
    for lane in samples.chunks_exact(n) {
        for ((a, b), v) in albedo.iter_mut().zip(&mut normal).zip(lane) {
            for j in 0..3 {
                a[j] += v[j];
                b[j] += v[j + 3];
            }
        }
    }
    // Keep subpixel coverage in the length of a mixed foreground/background
    // normal. Reconstruction and direct lane sums both use spp units.
    let inv = 1. / spp as f32;
    for (a, b) in albedo.iter_mut().zip(&mut normal) {
        for j in 0..3 {
            if !a[j].is_finite() || !b[j].is_finite() {
                return Err("non-finite camera guide".into());
            }
            a[j] = (a[j] * inv).clamp(0., 1.);
            b[j] = (b[j] * inv).clamp(-1., 1.);
        }
    }
    Ok((albedo, normal))
}

/// OIDN can leave an isolated HDR spike when one path carries most of a
/// pixel. Require agreement of the noisy and filtered images, and use the
/// brighter of their neighborhoods as support. Shrink only half the excess
/// above one stop of local contrast. Preserve hue and every raw film plane.
pub(super) fn filter_isolated(
    width: usize,
    raw: &[[f32; 3]],
    clean: &mut [[f32; 3]],
    stats: &[[f32; 3]],
) -> Result<()> {
    if width == 0 || raw.len() % width != 0 || raw.len() != clean.len() || raw.len() != stats.len() {
        return Err("invalid highlight guide".into());
    }
    let height = raw.len() / width;
    if width < 3 || height < 3 {
        return Ok(());
    }
    let mean = |v: [f32; 3]| (v[0] + v[1] + v[2]) / 3.;
    for i in width..raw.len() - width {
        if stats[i][0] <= 0.5 || i % width == 0 || i % width == width - 1 {
            continue;
        }
        let center = mean(clean[i]);
        let both = center.min(mean(raw[i]));
        if both <= 1. {
            continue;
        }
        // Adjacent candidates cannot both exceed twice the brighter
        // neighborhood. The immutable raw value also guards an earlier edit.
        let mut support = 0_f32;
        for row in [i - width, i, i + width] {
            for j in row - 1..=row + 1 {
                if j != i {
                    support = support.max(mean(raw[j])).max(mean(clean[j]));
                }
            }
        }
        if both > 2. * support {
            let gain = 0.5 + support / center;
            for c in &mut clean[i] {
                *c *= gain;
            }
        }
    }
    Ok(())
}

/// One symmetric diffusion step on residual noise left by the guide
/// network. Evaluate each edge from the original colors. Equal transfers
/// in opposite directions preserve the linear sum in each channel.
/// A constant signal has zero sample variance and a silhouette against
/// black has zero shared color, so neither edge receives a contribution.
pub(super) fn reduce_residual(width: usize, clean: &mut Plane, stats: &[[f32; 3]]) {
    debug_assert_eq!(clean.len(), stats.len());
    let mut next = clean.clone();
    let transfer = |i: usize, j: usize, out: &mut Plane| {
        let (a, b) = (clean[i], clean[j]);
        let noise = 3. * (stats[i][1] + stats[j][1]);
        let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let shared = 4. * dot(a, b);
        if !(noise > 0. && shared > 0. && noise.is_finite() && shared.is_finite()) {
            return;
        }
        let delta = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let d = dot(delta, delta);
        // Limit exchange by both relative color contrast (half strength
        // at one stop) and signal above the Monte Carlo noise estimate.
        // Four neighbors and self keep the update a convex combination.
        let w = 0.2 * (noise / (noise + d)) * (shared / (shared + 8. * d));
        for c in 0..3 {
            let flux = w * delta[c];
            out[i][c] += flux;
            out[j][c] -= flux;
        }
    };
    for start in (0..clean.len()).step_by(width) {
        for i in start..start + width {
            if i != start {
                transfer(i - 1, i, &mut next);
            }
            if start != 0 {
                transfer(i - width, i, &mut next);
            }
        }
    }
    *clean = next;
}

/// Keep a filtered beauty layer on the same linear scale as the raw passes
/// it will be composited with. Estimate each gain from this frame alone,
/// before curves or glare. Leave the raw film and guide planes untouched.
pub(super) fn match_radiance(raw: &[[f32; 3]], clean: &mut [[f32; 3]]) -> Result<()> {
    if raw.len() != clean.len() || raw.is_empty() {
        return Err("invalid color planes".into());
    }
    let mut source = [0.; 3];
    let mut filtered = [0.; 3];
    for (a, b) in raw.iter().zip(clean.iter()) {
        for c in 0..3 {
            source[c] += f64::from(a[c]);
            filtered[c] += f64::from(b[c]);
        }
    }
    let mut scale = [1.; 3];
    for c in 0..3 {
        if !source[c].is_finite() || !filtered[c].is_finite() {
            return Err("non-finite layer energy".into());
        }
        if source[c] >= 0. && filtered[c] > 0. {
            scale[c] = (source[c] / filtered[c]) as f32;
        }
    }
    for v in clean {
        for c in 0..3 {
            v[c] *= scale[c];
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{filter_isolated, fold, match_radiance, reduce_residual};

    #[test]
    fn single_path_hdr_spike_needs_both_neighborhoods_to_be_isolated() {
        let mut raw = [[1.; 3]; 9];
        raw[4] = [12., 6., 0.];
        let mut clean = raw;
        let mut share = [[0.5, 0., 0.]; 9];
        filter_isolated(3, &raw, &mut clean, &share).unwrap();
        assert_eq!(clean, raw);
        share[4][0] = 0.9;
        filter_isolated(3, &raw, &mut clean, &share).unwrap();
        assert_eq!(clean[4], [8., 4., 0.]);
        for supported in [true, false] {
            let mut src = raw;
            let mut out = raw;
            if supported {
                src[0] = [3.; 3];
            } else {
                out[0] = [3.; 3];
            }
            let before = out;
            filter_isolated(3, &src, &mut out, &share).unwrap();
            assert_eq!(out, before);
        }
        assert!(filter_isolated(3, &raw, &mut clean, &share[1..]).is_err());
    }

    #[test]
    fn variance_filter_conserves_color_and_respects_edges() {
        let red = [1., 0., 0.];
        let blue = [0., 0., 1.];
        let original = vec![red, [0.; 3], [0.8, 0., 0.], blue];
        let noisy = [[0., 1., 0.]; 4];
        let mut out = original.clone();
        reduce_residual(4, &mut out, &noisy);
        assert_eq!(out, original);
        reduce_residual(2, &mut out, &[[0.; 3]; 4]);
        assert_eq!(out, original);
        reduce_residual(2, &mut out, &[[0., f32::INFINITY, 0.]; 4]);
        assert_eq!(out, original);
        reduce_residual(2, &mut out, &noisy);
        assert!(out[0][0] < 1. && out[2][0] > 0.8);
        assert_eq!(out[1], [0.; 3]);
        assert_eq!(out[3], blue);
        let mut frame = vec![[0.1, 0.2, 0.3]; 9];
        frame[4] = [0.7, 0.5, 0.4];
        let input = frame.clone();
        reduce_residual(3, &mut frame, &[[0., 1., 0.]; 9]);
        for c in 0..3 {
            let sum = |v: &[[f32; 3]]| v.iter().map(|x| x[c]).sum::<f32>();
            assert!((sum(&input) - sum(&frame)).abs() < 1.0e-6);
            assert!(frame.iter().all(|x| (input[0][c]..=input[4][c]).contains(&x[c])));
        }
    }

    #[test]
    fn filtered_layer_preserves_channel_sums_and_spatial_ratios() {
        let raw = [[0., 2., 0.], [4., 1., 0.]];
        let mut clean = [[0.5, 2., 0.], [1.5, 4., 0.]];
        match_radiance(&raw, &mut clean).unwrap();
        assert_eq!(clean, [[1., 1., 0.], [3., 2., 0.]]);
        assert!(match_radiance(&raw, &mut clean[..1]).is_err());
        assert!(match_radiance(&[[f32::NAN; 3]], &mut clean[..1]).is_err());
    }

    #[test]
    fn camera_lanes_sum_in_order_and_normalize_once() {
        let mut lanes = [[0.; 6]; 4];
        lanes[0] = [2., 1., 0., -2., 0., 0.];
        lanes[2] = [1., 1., 0., 0., 1., 0.];
        lanes[3] = [0., 0., 2., 0., 0., 2.];
        let (albedo, normal) = fold(&lanes, 2, 4).unwrap();
        assert_eq!(albedo, [[0.75, 0.5, 0.], [0., 0., 0.5]]);
        assert_eq!(normal, [[-0.5, 0.25, 0.], [0., 0., 0.5]]);
        // A single reconstructed record per pixel is already in spp units.
        let weighted = [[3., 2., 0., -2., 1., 0.], [0., 0., 2., 0., 0., 2.]];
        assert_eq!(fold(&weighted, 2, 4).unwrap(), (albedo, normal));
        assert!(fold(&lanes, 2, 3).is_err());
        assert!(fold(&lanes, 3, 4).is_err());
        assert!(fold(&[], 2, 4).is_err());
        lanes[1][4] = f32::NAN;
        assert!(fold(&lanes, 2, 4).is_err());
    }
}
