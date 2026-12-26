//! Disc-free, low-frequency sky lighting. These worlds intentionally use
//! the preset-only map cache. The directional light controls shadow azimuth.
//! No dependence on the camera, scene size, frame number or a second sun.
use super::{fbm3, lerp_rgb, smoothstep, EnvPreset};

pub(super) fn radiance(preset: EnvPreset, [x, y, z]: [f32; 3]) -> [f32; 3] {
    // Linear scene radiance before the environment multiplier. A separate
    // horizon keeps the colour cue even when only a small strip is visible.
    let (rim, low, high, ground, veil, height, opacity) = match preset {
        EnvPreset::Dawn => (
            [1.94, 0.77, 0.32],
            [0.80, 0.41, 0.44],
            [0.085, 0.205, 0.47],
            [0.16, 0.092, 0.071],
            [1.95, 0.86, 0.53],
            0.147,
            0.54,
        ),
        EnvPreset::Noon => (
            [0.67, 1.10, 1.64],
            [0.226, 0.613, 1.34],
            [0.054, 0.205, 0.60],
            [0.198, 0.168, 0.132],
            [1.74, 1.91, 2.01],
            0.22,
            0.72,
        ),
        EnvPreset::CloudBank => (
            [1.12, 1.14, 1.16],
            [0.41, 0.512, 0.65],
            [0.56, 0.65, 0.81],
            [0.235, 0.222, 0.207],
            [1.32, 1.38, 1.46],
            0.16,
            0.86,
        ),
        EnvPreset::Moonlit => (
            [0.029, 0.065, 0.18],
            [0.0079, 0.019, 0.071],
            [0.0011, 0.0032, 0.019],
            [0.009, 0.011, 0.018],
            [0.079, 0.112, 0.245],
            0.21,
            0.23,
        ),
        _ => unreachable!(),
    };
    if z < 0. {
        return lerp_rgb(rim, ground, smoothstep(0., 0.21, -z).sqrt());
    }
    let base = lerp_rgb(
        lerp_rgb(rim, low, (z / height).min(1.)),
        high,
        smoothstep(0.055, 0.76, z).sqrt(),
    );
    // Sample on the sphere so there is no seam or singularity at the pole.
    // Stretch the cloud streaks horizontally near the horizon.
    let cloud = fbm3(4.7 * x + 1.6, 4.7 * y - 0.8, 13.5 * z + 4.0, 5);
    let threshold = if preset == EnvPreset::CloudBank { 0.34 } else { 0.525 };
    let coverage = smoothstep(threshold, threshold + 0.16, cloud) * smoothstep(0., 0.085, z) * opacity;
    lerp_rgb(base, veil, coverage)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn coloured_horizons_are_continuous_and_finite() {
        for p in [
            EnvPreset::Dawn,
            EnvPreset::Noon,
            EnvPreset::CloudBank,
            EnvPreset::Moonlit,
        ] {
            let below = radiance(p, [1., 0., -1e-6]);
            let above = radiance(p, [1., 0., 1e-6]);
            for i in 0..3 {
                assert!((below[i] - above[i]).abs() < 0.001);
            }
            for direction in [[0., 0., 1.], [0., 0., -1.], [0.8, 0., 0.6]] {
                assert!(radiance(p, direction).iter().all(|v| v.is_finite() && *v > 0.));
            }
        }
        let east = [1., 0., 0.];
        let dawn = radiance(EnvPreset::Dawn, east);
        let noon = radiance(EnvPreset::Noon, east);
        assert!(dawn[0] > 3. * dawn[2] && noon[2] > 2. * noon[0]);
        assert!(radiance(EnvPreset::Moonlit, east)[1] < 0.1 * noon[1]);
    }
}
