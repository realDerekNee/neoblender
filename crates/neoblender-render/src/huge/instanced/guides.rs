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
    // normal. The renderer passes these noisy guides directly to OIDN.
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
pub(super) fn filter_isolated(width: usize, raw: &[[f32; 3]], clean: &mut [[f32; 3]], share: &[f32]) -> Result<()> {
    if width == 0 || raw.len() % width != 0 || raw.len() != clean.len() || raw.len() != share.len() {
        return Err("invalid highlight guide".into());
    }
    let height = raw.len() / width;
    if width < 3 || height < 3 {
        return Ok(());
    }
    let mean = |v: [f32; 3]| (v[0] + v[1] + v[2]) / 3.;
    for i in width..raw.len() - width {
        if share[i] <= 0.5 || i % width == 0 || i % width == width - 1 {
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
    use super::{filter_isolated, fold, match_radiance};

    #[test]
    fn single_path_hdr_spike_needs_both_neighborhoods_to_be_isolated() {
        let mut raw = [[1.; 3]; 9];
        raw[4] = [12., 6., 0.];
        let mut clean = raw;
        let mut share = [0.5; 9];
        filter_isolated(3, &raw, &mut clean, &share).unwrap();
        assert_eq!(clean, raw);
        share[4] = 0.9;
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
        assert!(fold(&lanes, 2, 3).is_err());
        assert!(fold(&lanes, 3, 4).is_err());
        assert!(fold(&[], 2, 4).is_err());
        lanes[1][4] = f32::NAN;
        assert!(fold(&lanes, 2, 4).is_err());
    }
}
