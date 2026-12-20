//! Blender applies a linear Cycles Film multiplier in addition to view EV.
//! The renderer keeps scene radiance through transport and denoising. Apply
//! the multiplier once when producing either a display image or film RGB.
use serde_json::Value;

#[derive(Clone, Copy)]
pub(super) struct Exposure {
    pub view: f32,
    pub gain: f32,
}

impl Exposure {
    pub fn read(spec: &Value) -> Self {
        let view = spec["exposure"].as_f64().expect("missing view exposure") as f32;
        // Snapshots made before the film field existed had unity gain.
        let gain = spec
            .get("film_exposure")
            .map_or(1., |v| v.as_f64().expect("invalid film exposure") as f32);
        assert!(view.is_finite() && gain.is_finite() && gain >= 0., "invalid exposure");
        Self { view, gain }
    }

    pub fn display_ev(self) -> f32 {
        if self.gain == 0. {
            return -f32::MAX;
        }
        self.view + self.gain.log2()
    }

    // Production AOVs store a size header, then planar color, albedo and
    // normal (each an array of float3). Only the color is a film value.
    pub fn develop(self, bytes: &mut [u8]) {
        let (header, pixels) = bytes.split_at_mut(8);
        let width = u32::from_le_bytes(header[..4].try_into().unwrap()) as usize;
        let height = u32::from_le_bytes(header[4..].try_into().unwrap()) as usize;
        let count = width.checked_mul(height).unwrap();
        assert_eq!(pixels.len(), count.checked_mul(36).unwrap());
        if self.gain != 1. {
            for channel in pixels[..count * 12].chunks_exact_mut(4) {
                let value = f32::from_le_bytes((&*channel).try_into().unwrap()) * self.gain;
                assert!(value.is_finite());
                channel.copy_from_slice(&value.to_le_bytes());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn film_is_linear_and_view_is_in_stops() {
        let old = Exposure::read(&json!({"exposure": -1.0}));
        assert_eq!(old.display_ev(), -1.);
        let film = Exposure::read(&json!({"exposure": -1.0, "film_exposure": 5.0}));
        assert!((film.display_ev().exp2() - 2.5).abs() < 1e-6);
        assert_eq!(Exposure { gain: 0., ..film }.display_ev().exp2(), 0.);
        assert_eq!(Exposure { gain: 0.25, ..film }.display_ev(), -3.);
    }

    #[test]
    fn probe_only_develops_color_once_and_never_bakes_view_ev() {
        let mut aov = [2u32, 1].into_iter().flat_map(u32::to_le_bytes).collect::<Vec<_>>();
        aov.extend((0..18).flat_map(|i| (i as f32 * 0.25).to_le_bytes()));
        let initial = aov.clone();
        Exposure { gain: 1., view: 2. }.develop(&mut aov);
        assert_eq!(aov, initial);
        Exposure { gain: 5., view: 2. }.develop(&mut aov);
        assert_eq!(&aov[..8], &initial[..8]);
        for (i, px) in aov[8..32].chunks_exact(4).enumerate() {
            assert_eq!(f32::from_le_bytes(px.try_into().unwrap()), i as f32 * 1.25);
        }
        assert_eq!(&aov[32..], &initial[32..]);
    }

    #[test]
    #[should_panic(expected = "invalid exposure")]
    fn reject_negative_film() {
        Exposure::read(&json!({"exposure": 0., "film_exposure": -1.}));
    }
}
