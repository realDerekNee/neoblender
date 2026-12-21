//! Per-scene transport, also the exact layout at the start of Metal Params.
//! Only diagnostic overrides are process-wide. Never cache the scene's RNA.
use neoblender_ir::{CyclesSettings, Scene};

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Transport {
    pub diffuse: u32,
    pub glossy: u32,
    pub transmission: u32,
    pub transparent: u32,
    pub direct: f32,
    pub indirect: f32,
    pub inv_blur: f32,
    pub caustics: u32,
    pub volume: u32,
    pub directional: u32,
    pub flat_lights: u32,
    // The compact ray generator uses the final word independently of light selection.
    pub packet_shift: u32,
}

impl Transport {
    pub fn resolve(scene: &Scene) -> Self {
        let mut values = scene.cycles;
        let rs = scene.render_settings;
        if values.is_none() && (rs.clamp_indirect.is_some() || rs.filter_glossy.is_some()) {
            let mut c = CyclesSettings::default();
            if let Some(n) = rs.clamp_indirect {
                c.sample_clamp_indirect = n;
            }
            if let Some(n) = rs.filter_glossy {
                c.blur_glossy = n;
            }
            values = Some(c);
        }
        if scene.cycles.is_none() && !super::physics_reference() {
            if let Some(r) = super::source() {
                values = Some(CyclesSettings {
                    max_bounces: r.max,
                    diffuse_bounces: r.diffuse,
                    glossy_bounces: r.glossy,
                    transmission_bounces: r.transmission,
                    volume_bounces: r.volume,
                    transparent_max_bounces: r.transparent,
                    sample_clamp_indirect: r.indirect,
                    blur_glossy: r.blur,
                    ..CyclesSettings::default()
                });
            }
        }
        Self::new(values, super::physics_reference(), super::physics_unclamped())
    }

    pub fn depth(scene: &Scene, requested: u32) -> u32 {
        if super::physics_reference() {
            requested.max(1)
        } else {
            scene
                .cycles
                .map_or_else(|| super::source().map_or(requested, |r| r.max), |c| c.max_bounces)
        }
    }

    fn new(source: Option<CyclesSettings>, reference: bool, unclamped: bool) -> Self {
        let c = if reference {
            CyclesSettings {
                glossy_bounces: 12,
                blur_glossy: 0.,
                ..Default::default()
            }
        } else {
            source.unwrap_or_default()
        };
        // Cycles compares the sum of absolute RGB values, not luminance.
        let scale = if reference || unclamped { 0. } else { 3. };
        Self {
            diffuse: c.diffuse_bounces,
            glossy: c.glossy_bounces,
            transmission: c.transmission_bounces,
            transparent: c.transparent_max_bounces,
            volume: c.volume_bounces,
            direct: c.sample_clamp_direct.max(0.) * scale,
            indirect: c.sample_clamp_indirect.max(0.) * scale,
            inv_blur: if c.blur_glossy > 0. { c.blur_glossy.recip() } else { 0. },
            caustics: u32::from(c.caustics_reflective) | (u32::from(c.caustics_refractive) << 1),
            directional: u32::from(!reference && source.is_some()),
            flat_lights: u32::from(!reference && !c.use_light_tree),
            packet_shift: 0,
        }
    }

    pub fn clamp(self, rgb: [f32; 3], bounce: i32) -> [f32; 3] {
        let limit = if bounce > 0 { self.indirect } else { self.direct };
        let sum = rgb[0].abs() + rgb[1].abs() + rgb[2].abs();
        if limit > 0. && sum > limit {
            super::scale(rgb, limit / sum)
        } else {
            rgb
        }
    }

    #[cfg(target_os = "macos")]
    pub fn steps(self, total: u32, alpha: bool, transmission: bool, reference: bool) -> usize {
        let depth = if alpha || transmission || reference {
            total
        } else {
            // Volume scattering can continue the path without a surface hit.
            total.min(self.diffuse.saturating_add(self.glossy).saturating_add(self.volume))
        };
        let extra = if alpha { self.transparent } else { 0 };
        depth.saturating_add(extra).saturating_add(2).min(64) as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_os = "macos")]
    #[test]
    fn r7_volume_steps_are_independent_of_surface_limits() {
        let c = Transport {
            volume: 3,
            ..Default::default()
        };
        assert_eq!(c.steps(12, false, false, false), 5);
        assert_eq!(c.steps(1, false, false, false), 3);
        assert_eq!(c.steps(12, false, false, true), 14);
    }

    // Mirrored by the NB_REF specialization in metal_pt.metal. Product
    // closures of different scenes must still follow their own R7 flags.
    #[test]
    fn r7_strict_closure_constants_do_not_escape_into_product() {
        for mask in 0..4 {
            let c = CyclesSettings {
                caustics_reflective: mask & 1 != 0,
                caustics_refractive: mask & 2 != 0,
                ..Default::default()
            };
            for unclamped in [false, true] {
                for source in [None, Some(c)] {
                    let strict = Transport::new(source, true, unclamped);
                    assert_eq!((strict.directional, strict.caustics), (0, 3));
                    let product = Transport::new(source, false, unclamped);
                    let expected = if source.is_some() { (1, mask) } else { (0, 3) };
                    assert_eq!((product.directional, product.caustics), expected);
                }
            }
        }
    }

    #[test]
    fn r8_packet_shift_is_independent_of_light_selection() {
        assert_eq!(std::mem::size_of::<Transport>(), 48);
        assert_eq!(std::mem::offset_of!(Transport, flat_lights), 40);
        assert_eq!(std::mem::offset_of!(Transport, packet_shift), 44);
        for enabled in [false, true] {
            let scene = CyclesSettings {
                use_light_tree: enabled,
                ..Default::default()
            };
            let mut t = Transport::new(Some(scene), false, false);
            assert_eq!(t.packet_shift, 0);
            t.packet_shift = 3;
            assert_eq!(t.flat_lights, u32::from(!enabled));
            assert_eq!(t.packet_shift, 3);
        }
    }

    #[test]
    fn r8_light_selection_is_per_scene_and_never_overrides_reference() {
        let legacy: CyclesSettings = serde_json::from_str(r#"{"use_light_tree":false}"#).unwrap();
        assert_eq!(Transport::new(Some(legacy), false, false).flat_lights, 1);
        assert_eq!(Transport::new(Some(legacy), true, false).flat_lights, 0);
        assert_eq!(Transport::new(None, false, false).flat_lights, 0);
        assert!(serde_json::from_str::<CyclesSettings>("{}").unwrap().use_light_tree);
    }

    #[test]
    fn r7_defaults_distinguish_omitted_values_and_zero() {
        let partial: CyclesSettings = serde_json::from_str(
            r#"{"glossy_bounces":0,"sample_clamp_direct":0.25,"blur_glossy":2.0,"caustics_refractive":false}"#,
        )
        .unwrap();
        let a = Transport::new(Some(partial), false, false);
        assert_eq!((a.glossy, a.indirect, a.caustics, a.inv_blur), (0, 30., 1, 0.5));
        assert_eq!(a.clamp([2., -1., 0.], -1), [0.5, -0.25, 0.]);
        assert_eq!(a.clamp([20., 40., 0.], 1), [10., 20., 0.]);
        let b = Transport::new(None, false, false);
        assert_eq!((b.glossy, b.inv_blur, b.caustics), (4, 1., 3));
        assert_eq!(b.clamp([100.; 3], 0), [100.; 3]);
        assert_eq!(
            Transport::new(Some(partial), true, false),
            Transport::new(None, true, true)
        );
        assert_eq!(std::mem::size_of::<Transport>(), 48);
    }
}
