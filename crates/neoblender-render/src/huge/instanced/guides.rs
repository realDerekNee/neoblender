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
    use super::{fold, match_radiance};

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
