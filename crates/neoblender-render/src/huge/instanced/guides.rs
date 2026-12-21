//! Camera features are private to a denoising request. The compositor's
//! raw Emit, AO and Noisy Image streams keep their original layout.
use super::Result;
use rayon::prelude::*;

type Plane = Vec<[f32; 3]>;

/// Layout of a Metal float4 at the end of the final film reconstruction.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct PathStats {
    peak_share: f32,
    pub(super) variance: f32,
    weight_squared: f32,
    primary_share: f32,
}
const _: () = assert!(std::mem::size_of::<PathStats>() == 16);

pub(super) fn fold(samples: &[[f32; 6]], n: usize, spp: u32) -> Result<(Plane, Plane)> {
    if n == 0 || spp == 0 || samples.is_empty() || samples.len() % n != 0 || spp as usize % (samples.len() / n) != 0 {
        return Err("invalid camera guide lanes".into());
    }
    let mut albedo = vec![[0.; 3]; n];
    let mut normal = vec![[0.; 3]; n];
    // Complete each disjoint block before touching the next one. Reduce
    // lanes in the original order and keep fractional normal coverage.
    let inv = 1. / spp as f32;
    const BLOCK: usize = 4096;
    albedo
        .par_chunks_mut(BLOCK)
        .zip(normal.par_chunks_mut(BLOCK))
        .enumerate()
        .try_for_each(|(block, (albedo, normal))| -> Result<()> {
            let begin = block * BLOCK;
            for lane in samples.chunks_exact(n) {
                for ((a, b), v) in albedo.iter_mut().zip(normal.iter_mut()).zip(&lane[begin..]) {
                    for j in 0..3 {
                        a[j] += v[j];
                        b[j] += v[j + 3];
                    }
                }
            }
            for (a, b) in albedo.iter_mut().zip(normal) {
                for j in 0..3 {
                    if !a[j].is_finite() || !b[j].is_finite() {
                        return Err("non-finite camera guide".into());
                    }
                    a[j] = (a[j] * inv).clamp(0., 1.);
                    b[j] = (b[j] * inv).clamp(-1., 1.);
                }
            }
            Ok(())
        })?;
    Ok((albedo, normal))
}

/// Restore a measured edge where the color network lost local contrast.
/// A single gain preserves chromaticity. Work from an immutable snapshot
/// so that neither scan direction nor neighboring corrections feed back.
pub(super) fn restore_contrast(
    width: usize,
    raw: &[[f32; 3]],
    clean: &mut [[f32; 3]],
    stats: &[PathStats],
    guides: &(Plane, Plane),
) {
    let (albedo, normal) = guides;
    if width < 3 || clean.len() / width < 3 {
        return;
    }
    let energy = |[r, g, b]: [f32; 3]| (r + g + b).max(0.);
    let original: Vec<_> = clean.iter().copied().map(energy).collect();
    let rows = clean.len() / width;
    for y in 1..rows - 1 {
        for x in 1..width - 1 {
            let i = y * width + x;
            let center = original[i];
            let measured = energy(raw[i]);
            let ring = |p: &[f32]| (p[i - 1] + p[i + 1] + p[i - width] + p[i + width]) * 0.25;
            let around = ring(&original);
            if center <= 0. || (center - around) * (measured - center) <= 0. {
                continue;
            }
            // Do not bring back a bright isolated path. The guide may
            // itself carry the same sample and cannot count as evidence.
            if center > around && stats[i].peak_share - stats[i].primary_share > 0.5 {
                continue;
            }
            let variation = |p: &Plane| {
                let mut sum = 0.;
                for j in 0..3 {
                    let mean = (p[i - 1][j] + p[i + 1][j] + p[i - width][j] + p[i + width][j]) * 0.25;
                    sum += (p[i][j] - mean).powi(2);
                }
                sum
            };
            let edge = variation(albedo) + variation(normal);
            // Geometry and reflectance give extra support. A reflection
            // or cast shadow can have neither. Fade at hard steps, bound
            // the gain to half a pixel's energy and never pass the raw value.
            // Start at one third. The transition scale is squared
            // distance in the two bounded RGB guides, not radiance.
            let support = (edge + 0.008) / (edge + 0.024);
            let d = (center - around) / (center + around);
            let bound = support * 4. * d.abs() / (1. + 16. * d * d);
            let gain = 1. + ((measured - center) / center).clamp(-bound, bound);
            for v in &mut clean[i] {
                *v *= gain;
            }
        }
    }
}

/// OIDN can leave an isolated HDR spike when one path carries most of a
/// pixel. Require agreement of the noisy and filtered images, and use the
/// brighter of their neighborhoods as support. Shrink only half the excess
/// above one stop of local contrast. Preserve hue and every raw film plane.
pub(super) fn filter_isolated(
    width: usize,
    raw: &[[f32; 3]],
    clean: &mut [[f32; 3]],
    stats: &[PathStats],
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
        if stats[i].peak_share - stats[i].primary_share <= 0.5 || i % width == 0 || i % width == width - 1 {
            continue;
        }
        let center = mean(clean[i]);
        let both = center.min(mean(raw[i]));
        if both <= 0. {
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
pub(super) fn reduce_residual(width: usize, clean: &mut Plane, stats: &[PathStats]) {
    debug_assert_eq!(clean.len(), stats.len());
    let mut next = clean.clone();
    let transfer = |i: usize, j: usize, out: &mut Plane| {
        let (a, b) = (clean[i], clean[j]);
        let noise = 3. * (stats[i].variance + stats[j].variance);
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

/// A single noisy path can occupy several adjacent pixels after camera
/// reconstruction. Before OIDN, exchange as much as the brighter side's
/// uncertainty permits, using material and normal guides to limit leakage.
/// Rates are ratios: a change in exposure leaves all decisions unchanged.
pub(super) fn reduce_scattered(
    width: usize,
    raw: &[[f32; 3]],
    stats: &[PathStats],
    albedo: &[[f32; 3]],
    normal: &[[f32; 3]],
) -> Plane {
    use rayon::prelude::*;

    debug_assert!(width > 0 && raw.len() % width == 0);
    debug_assert_eq!(raw.len(), stats.len());
    debug_assert_eq!(raw.len(), albedo.len());
    debug_assert_eq!(raw.len(), normal.len());
    let height = raw.len() / width;
    let sum = |c: [f32; 3]| c[0] + c[1] + c[2];
    let rates: Vec<_> = stats
        .par_iter()
        .zip(raw)
        .map(|(s, &color)| {
            let mean = sum(color) / 3.;
            if !(s.variance > 0. && s.variance.is_finite() && mean > 0.) {
                return (0., 1.);
            }
            // Require both a large individual contribution and a noisy
            // estimate of the mean. Protect light already present before
            // the first BSDF bounce, including thin specular highlights.
            let risk = (s.variance.sqrt() / mean).min(4. / 3. * s.peak_share);
            let t = ((risk - 0.1) / 0.35).clamp(0., 1.);
            // Even assigning all primary illumination to the peak path
            // leaves at least this much energy from later bounces. Once
            // one such path supplies a majority, its color contrast is
            // unreliable evidence of a geometric edge.
            let indirect = (2. * (s.peak_share - s.primary_share)).clamp(0., 1.).powi(2);
            let amount = t * t * (3. - 2. * t) * (1. - s.primary_share).powi(2).max(indirect);
            (amount, 1. - 0.75 * indirect)
        })
        .collect();

    let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let dist = |a: [f32; 3], b: [f32; 3]| {
        let d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        dot(d, d)
    };
    let mut clean = raw.to_vec();
    let mut next = vec![[0.; 3]; clean.len()];
    // Evaluate both directions of each edge from the same immutable
    // input. Each edge carries equal and opposite flux. The eight weights
    // sum to at most 8/9, including at image boundaries.
    for step in [1, 2, 4, 8, 1] {
        next.par_chunks_mut(width).enumerate().for_each(|(y, row)| {
            for (x, out) in row.iter_mut().enumerate() {
                let i = y * width + x;
                let a = clean[i];
                *out = a;
                let neighbors = |p: usize| [p.wrapping_sub(step), p, p + step];
                for yy in neighbors(y) {
                    if yy >= height {
                        continue;
                    }
                    for xx in neighbors(x) {
                        if xx >= width || (yy == y && xx == x) {
                            continue;
                        }
                        let j = yy * width + xx;
                        let b = clean[j];
                        let (rate, trust) = if sum(a) > sum(b) {
                            rates[i]
                        } else if sum(a) < sum(b) {
                            rates[j]
                        } else {
                            (rates[i].0.min(rates[j].0), rates[i].1.max(rates[j].1))
                        };
                        if rate == 0. || dot(a, b) <= 0. {
                            continue;
                        }
                        let scale = dot(albedo[i], albedo[i]) + dot(albedo[j], albedo[j]);
                        let color_edge = dist(albedo[i], albedo[j]) / (scale + 0.01);
                        let contrast = (sum(a) - sum(b)) / (sum(a).abs() + sum(b).abs()).max(f32::MIN_POSITIVE);
                        let edge = 1.
                            + trust
                                * (5. * color_edge
                                    + 4. * dist(normal[i], normal[j])
                                    + step as f32 * contrast * contrast);
                        let w = rate / (9. * edge);
                        for c in 0..3 {
                            out[c] += w * (b[c] - a[c]);
                        }
                    }
                }
            }
        });
        std::mem::swap(&mut next, &mut clean);
    }
    clean
}

/// Keep a filtered beauty layer on the same linear scale as the raw passes
/// it will be composited with. Estimate each gain from this frame alone,
/// before curves or glare. Leave the raw film and guide planes untouched.
///
/// For independent camera samples in media, only match first-hit light.
/// Using the same primary fraction p for both estimates and the update
/// restores sum(p * raw) while leaving (1 - p) * clean alone. This
/// avoids putting indirectly lit outliers back into the filtered beauty.
pub(super) fn match_radiance(raw: &[[f32; 3]], clean: &mut [[f32; 3]], primary: Option<&[PathStats]>) -> Result<()> {
    if raw.len() != clean.len() || raw.is_empty() || primary.is_some_and(|p| p.len() != raw.len()) {
        return Err("invalid color planes".into());
    }
    let mut source = [0.; 3];
    let mut filtered = [0.; 3];
    let weight = |i: usize| primary.map_or(1., |p| p[i].primary_share);
    for (i, (a, b)) in raw.iter().zip(clean.iter()).enumerate() {
        let p = f64::from(weight(i));
        for c in 0..3 {
            source[c] += p * f64::from(a[c]);
            filtered[c] += p * f64::from(b[c]);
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
    for (i, v) in clean.iter_mut().enumerate() {
        let p = weight(i);
        for c in 0..3 {
            v[c] *= (1. - p) + p * scale[c];
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{filter_isolated, fold, match_radiance, reduce_residual, reduce_scattered, PathStats};

    #[test]
    fn contrast_needs_a_measured_edge_and_protects_indirect_spikes() {
        let run = |measured: f32, feature: f32, indirect: f32| {
            let mut image = vec![[1., 2., 3.]; 9];
            image[4] = [1.25, 2.5, 3.75];
            let mut raw = image.clone();
            raw[4] = [measured, 2. * measured, 3. * measured];
            let mut guides = (vec![[0.; 3]; 9], vec![[0.; 3]; 9]);
            guides.0[4] = [feature; 3];
            let mut stats = [PathStats::default(); 9];
            stats[4].peak_share = indirect;
            super::restore_contrast(3, &raw, &mut image, &stats, &guides);
            assert_eq!(image[0], [1., 2., 3.]);
            assert_eq!(image[4][1], 2. * image[4][0]);
            image[4][0]
        };
        assert_eq!(run(0.75, 1., 0.), 1.25);
        assert_eq!(run(10., 1., 0.95), 1.25);
        assert_eq!(run(1.3, 1., 0.), 1.3);
        let supported = run(10., 1., 0.);
        assert!(1.25 < run(10., 0., 0.) && run(10., 0., 0.) < supported);
        assert!(supported <= 1.5 * 1.25);
    }

    #[test]
    fn contrast_is_exposure_invariant_and_skips_flat_and_tiny_images() {
        let run = |scale: f32| {
            let mut image = vec![[scale; 3]; 16];
            let mut raw = image.clone();
            image[5] = [scale * 0.8; 3];
            raw[5] = [0.; 3];
            let guides = (vec![[1.; 3]; 16], vec![[0.; 3]; 16]);
            let stats = [PathStats::default(); 16];
            super::restore_contrast(2, &raw, &mut image, &stats, &guides);
            assert_eq!(image[5][0], scale * 0.8);
            super::restore_contrast(4, &raw, &mut image, &stats, &guides);
            assert_eq!(image[10], [scale; 3]);
            assert!(image[5][0] < scale * 0.8);
            image[5][0] / scale
        };
        assert_eq!(run(0.03125), run(1024.));
    }

    #[test]
    fn single_path_hdr_spike_needs_both_neighborhoods_to_be_isolated() {
        let mut raw = [[1.; 3]; 9];
        raw[4] = [12., 6., 0.];
        let mut clean = raw;
        let mut share = [PathStats {
            peak_share: 0.5,
            ..Default::default()
        }; 9];
        filter_isolated(3, &raw, &mut clean, &share).unwrap();
        assert_eq!(clean, raw);
        share[4].peak_share = 0.9;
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
        let noisy = [PathStats {
            variance: 1.,
            ..Default::default()
        }; 4];
        let mut out = original.clone();
        reduce_residual(4, &mut out, &noisy);
        assert_eq!(out, original);
        reduce_residual(2, &mut out, &[PathStats::default(); 4]);
        assert_eq!(out, original);
        reduce_residual(
            2,
            &mut out,
            &[PathStats {
                variance: f32::INFINITY,
                ..Default::default()
            }; 4],
        );
        assert_eq!(out, original);
        reduce_residual(2, &mut out, &noisy);
        assert!(out[0][0] < 1. && out[2][0] > 0.8);
        assert_eq!(out[1], [0.; 3]);
        assert_eq!(out[3], blue);
        let mut frame = vec![[0.1, 0.2, 0.3]; 9];
        frame[4] = [0.7, 0.5, 0.4];
        let input = frame.clone();
        reduce_residual(3, &mut frame, &[noisy[0]; 9]);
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
        match_radiance(&raw, &mut clean, None).unwrap();
        assert_eq!(clean, [[1., 1., 0.], [3., 2., 0.]]);
        assert!(match_radiance(&raw, &mut clean[..1], None).is_err());
        assert!(match_radiance(&[[f32::NAN; 3]], &mut clean[..1], None).is_err());
    }

    #[test]
    fn primary_match_leaves_indirect_outliers_out_of_the_gain() {
        let stats = [0., 0.5, 1.].map(|primary_share| PathStats {
            primary_share,
            ..Default::default()
        });
        for exposure in [0.03125, 1., 64.] {
            let raw = [[1.0e5 * exposure; 3], [4. * exposure; 3], [4. * exposure; 3]];
            let mut clean = [[2. * exposure; 3]; 3];
            assert!(match_radiance(&raw, &mut clean, Some(&stats[..1])).is_err());
            match_radiance(&raw, &mut clean, Some(&stats)).unwrap();
            assert_eq!(clean, [[2. * exposure; 3], [3. * exposure; 3], [4. * exposure; 3]]);
        }
        let mut black = [[0.; 3]; 3];
        match_radiance(&[[1.; 3]; 3], &mut black, Some(&stats)).unwrap();
        assert_eq!(black, [[0.; 3]; 3]);
    }

    #[test]
    fn scattered_footprint_tracks_path_evidence_and_preserves_energy() {
        let run = |scale: f32, peak_share: f32, primary_share: f32, variance: f32| {
            let mut raw = vec![[scale; 3]; 35];
            let mut stats = [PathStats::default(); 35];
            for i in [16, 17, 18] {
                raw[i] = [8. * scale, 6. * scale, 4. * scale];
                stats[i] = PathStats {
                    peak_share,
                    primary_share,
                    variance: variance * scale * scale,
                    ..Default::default()
                };
            }
            raw[10] = [0.; 3];
            let out = reduce_scattered(7, &raw, &stats, &[[0.4; 3]; 35], &[[0., 0., 1.]; 35]);
            assert_eq!(out[10], raw[10]);
            for c in 0..3 {
                let sum = |x: &[[f32; 3]]| x.iter().map(|v| v[c]).sum::<f32>();
                assert!((sum(&out) - sum(&raw)).abs() < 1.0e-4 * scale);
            }
            (raw, out)
        };
        for (peak, direct, variance) in [(0., 0., 36.), (0.95, 1., 36.), (0.95, 0., 0.)] {
            let (raw, out) = run(1., peak, direct, variance);
            assert_eq!(raw, out);
        }
        let (raw, filtered) = run(1., 0.95, 0., 36.);
        assert!(filtered[17][0] < raw[17][0] * 0.6);
        let (_, dim) = run(0.03125, 0.95, 0., 36.);
        for (a, b) in dim.iter().zip(&filtered) {
            assert_eq!(a.map(|c| c * 32.), *b);
        }
    }

    #[test]
    fn only_a_dominant_indirect_contribution_can_relax_an_edge() {
        let mut raw = vec![[1.; 3]; 9];
        raw[4] = [8.; 3];
        let mut normals = [[0., 0., 1.]; 9];
        normals[4] = [1., 0., 0.];
        let filtered = |peak, primary| {
            let mut stats = [PathStats::default(); 9];
            stats[4] = PathStats {
                peak_share: peak,
                primary_share: primary,
                variance: 36.,
                ..Default::default()
            };
            let mut plane = reduce_scattered(3, &raw, &stats, &[[0.5; 3]; 9], &normals);
            filter_isolated(3, &raw, &mut plane, &stats).unwrap();
            plane[4][0]
        };
        assert_eq!(filtered(1., 1.), 8.);
        assert!(filtered(0.9, 0.35) < filtered(0.6, 0.35));
    }

    #[test]
    fn isolated_test_is_relative_to_nearby_radiance() {
        let mut raw = [[0.01; 3]; 9];
        raw[4] = [0.1; 3];
        let mut out = raw;
        let stats = [PathStats {
            peak_share: 0.9,
            ..Default::default()
        }; 9];
        filter_isolated(3, &raw, &mut out, &stats).unwrap();
        assert!(out[4][0] < raw[4][0]);
        assert_eq!(out[0], raw[0]);
    }

    #[test]
    fn guide_blocks_do_not_mix_pixels_at_a_partial_boundary() {
        let n = 4099;
        let mut lanes = vec![[0.; 6]; n * 2];
        lanes[4095][1] = 1.;
        lanes[4096 + n][2] = 1.;
        lanes[n * 2 - 1][4] = -1.;
        let (albedo, normal) = fold(&lanes, n, 2).unwrap();
        assert_eq!(albedo[4095], [0., 0.5, 0.]);
        assert_eq!(albedo[4096], [0., 0., 0.5]);
        assert_eq!(normal[n - 1], [0., -0.5, 0.]);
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
