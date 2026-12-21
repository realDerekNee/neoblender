//! Camera features are private to a denoising request. The compositor's
//! raw Emit, AO and Noisy Image streams keep their original layout.
use super::Result;
use rayon::prelude::*;

type Plane = Vec<[f32; 3]>;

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

#[cfg(test)]
mod tests {
    use super::fold;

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
