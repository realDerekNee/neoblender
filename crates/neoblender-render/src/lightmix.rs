//! Per-light radiance for editing stills without tracing paths again.
//!
//! Contract: each contribution goes to exactly one group, *after* the path tracer's clamp.
//! The sum at unit gain is the raw pixel (up to summation error). Every pass uses the
//! actual per-pixel sample count. Never denoise the groups individually. Changing the
//! light shapes, transforms, material or camera requires a new frame.

use crate::{ImageBuffer, PathTraceOptions, PathTraceStats};
use neoblender_ir::{EvaluatedFrame, Scene};
use rayon::prelude::*;
use std::collections::BTreeMap;

pub(crate) struct GroupPlan {
    pub names: Vec<String>,
    pub indices: Vec<u32>,
}

impl GroupPlan {
    fn new(scene: &Scene, aliases: &BTreeMap<String, String>) -> Result<Self, String> {
        let mut names = vec!["world".to_owned(), "emissive".to_owned()];
        let mut indices = Vec::new();
        for id in aliases.keys() {
            if !scene.lights.iter().any(|l| &l.id == id) {
                return Err(format!("unknown light {id:?}"));
            }
        }
        // Same order and predicate as pathtracer::build_lights.
        for l in &scene.lights {
            if l.energy <= 0. {
                continue;
            }
            let name = aliases.get(&l.id).unwrap_or(&l.id);
            if name.trim().is_empty() || matches!(name.as_str(), "world" | "emissive") {
                return Err(format!("invalid or reserved light group {name:?}, supply an alias"));
            }
            let index = names.iter().position(|n| n == name).unwrap_or_else(|| {
                names.push(name.clone());
                names.len() - 1
            });
            if index >= 10 {
                return Err("LightMix supports 8 analytic groups, combine lights with render_hdr_grouped".into());
            }
            indices.push(index as u32);
        }
        Ok(Self { names, indices })
    }
}

/// Scene-linear RGB in scanline order, before display transforms and bloom.
pub struct HdrFrame {
    pub width: u32,
    pub height: u32,
    /// Denoised if requested.
    pub beauty: Vec<[f32; 3]>,
    pub raw: Vec<[f32; 3]>,
    pub albedo: Vec<[f32; 3]>,
    pub normal: Vec<[f32; 3]>,
    /// Mean primary ray distance, with a miss counted as 65000 scene units.
    pub depth: Vec<f32>,
    pub groups: BTreeMap<String, Vec<[f32; 3]>>,
    pub stats: PathTraceStats,
    pub(crate) opts: PathTraceOptions,
    pub(crate) transmissive: bool,
}

/// Capture up to eight active analytic light IDs plus world and emissive.
pub fn render_hdr(scene: &Scene, frame: &EvaluatedFrame, opts: &PathTraceOptions) -> Result<HdrFrame, String> {
    render_hdr_grouped(scene, frame, opts, &BTreeMap::new())
}

/// Capture a Metal still. A light id omitted from `aliases` is its own group.
/// Incompatible inputs return an error so a caller can use the ordinary renderer.
pub fn render_hdr_grouped(
    scene: &Scene,
    frame: &EvaluatedFrame,
    opts: &PathTraceOptions,
    aliases: &BTreeMap<String, String>,
) -> Result<HdrFrame, String> {
    if opts.window.is_some() || scene.environment.raster_fog.is_some() {
        return Err("LightMix requires full frames without raster fog".into());
    }
    let plan = GroupPlan::new(scene, aliases)?;
    crate::pathtracer::capture_hdr(scene, frame, opts, plan)
}

impl HdrFrame {
    /// Change linear RGB gains, then denoise the composite once. Interactive
    /// Metal edits use the resident fast network through 64 spp by default.
    /// Omitted groups retain unit gain. This is a preview of a light edit: clamping,
    /// guide colors and the sampling distribution remain those of the original shot.
    pub fn relight(&self, gains: &BTreeMap<String, [f32; 3]>) -> Result<(Vec<[f32; 3]>, PathTraceStats), String> {
        self.mix(gains, false)
    }

    /// Apply the same edit with OIDN's high quality network and accurate
    /// guide prefilters when available. Explicit denoiser settings win.
    pub fn relight_quality(
        &self,
        gains: &BTreeMap<String, [f32; 3]>,
    ) -> Result<(Vec<[f32; 3]>, PathTraceStats), String> {
        self.mix(gains, true)
    }

    fn mix(
        &self,
        gains: &BTreeMap<String, [f32; 3]>,
        quality: bool,
    ) -> Result<(Vec<[f32; 3]>, PathTraceStats), String> {
        let n = self.width as usize * self.height as usize;
        if self.raw.len() != n || self.albedo.len() != n || self.normal.len() != n {
            return Err("invalid HDR buffer dimensions".into());
        }
        let mut changed = false;
        for (key, gain) in gains {
            if !gain.iter().all(|x| x.is_finite() && *x >= 0.0) {
                return Err(format!("invalid RGB gain for {key:?}"));
            }
            let layer = self
                .groups
                .get(key)
                .ok_or_else(|| format!("unknown light group {key:?}"))?;
            if layer.len() != n {
                return Err("invalid group dimensions".into());
            }
            if *gain != [1.; 3] {
                changed = true;
            }
        }
        if !changed {
            return Ok((
                self.beauty.clone(),
                PathTraceStats {
                    device: self.stats.device,
                    denoiser: "cached",
                    ..Default::default()
                },
            ));
        }
        // Form a positive sum. Subtracting a bright light from raw loses the
        // remaining dim channels to cancellation, especially on glossy edges.
        if self.groups.values().any(|l| l.len() != n) {
            return Err("invalid group dimensions".into());
        }
        let active: Vec<_> = self
            .groups
            .iter()
            .filter_map(|(key, layer)| {
                let gain = gains.get(key).copied().unwrap_or([1.; 3]);
                (gain != [0.; 3]).then_some((layer, gain))
            })
            .collect();
        let mut mixed = vec![[0.; 3]; n];
        mixed.par_chunks_mut(4096).enumerate().for_each(|(block, chunk)| {
            for &(layer, gain) in &active {
                for (p, l) in chunk.iter_mut().zip(&layer[block * 4096..]) {
                    for c in 0..3 {
                        p[c] += gain[c] * l[c];
                    }
                }
            }
        });
        if active.is_empty() {
            return Ok((
                mixed,
                PathTraceStats {
                    device: self.stats.device,
                    denoiser: "none",
                    ..Default::default()
                },
            ));
        }
        crate::pathtracer::relight_hdr(self, mixed, quality)
    }

    /// Apply bloom, exposure, display transform and lens/film look without tracing or denoising.
    pub fn display(
        &self,
        hdr: &[[f32; 3]],
        scene: &Scene,
        view: crate::ViewTransform,
        exposure: f32,
    ) -> Result<ImageBuffer, String> {
        if hdr.len() != self.width as usize * self.height as usize || !exposure.is_finite() {
            return Err("invalid display input".into());
        }
        let mut opts = self.opts.clone();
        opts.exposure = exposure;
        opts.view = view;
        let mut img = crate::pathtracer::display_hdr(&opts, hdr, scene.environment.bloom.as_ref());
        if let Some(look) = &scene.environment.look {
            crate::look::apply_look_in_frame(&mut img, look, opts.seed, [0, 0, self.width, self.height]);
        }
        Ok(img)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn scene(src: &str) -> Scene {
        let mut session = neoblender_dsl::SceneSession::new();
        session.eval_script(src, true).unwrap();
        session.scene
    }

    #[test]
    fn core_furnace_energy() {
        let mut s = scene("floor = plane(20,20) | mat(\"matte_white\", color=#ffffff, ior=1.0)");
        s.environment.preset = neoblender_ir::EnvPreset::Solid;
        s.environment.bg_color = [1.; 3];
        s.lights.clear();
        let cam = crate::ProgressiveCamera {
            eye: [0., 0., 1.],
            fwd: [0., 0., -1.],
            right: [1., 0., 0.],
            up: [0., 1., 0.],
            half_w: 0.05,
            half_h: 0.05,
            aperture: 0.,
            focus: 1.,
        };
        for radiance in [0., 0.125, 1., 3.] {
            s.environment.strength = radiance;
            let frame = neoblender_kernel::evaluate_frame(&s, 0.);
            let mut p = crate::Progressive::new(&s, &frame, 8);
            let result = p.render_rows(&cam, 2, 2, 0, 2, 4096, 3, 0);
            for pixel in result.chunks_exact(9) {
                for c in &pixel[..3] {
                    assert!(
                        (c / 4096. - radiance).abs() <= 0.005 * radiance,
                        "{} vs {radiance}",
                        c / 4096.
                    );
                }
            }
        }
    }

    #[test]
    fn core_group_plan_filters_and_validates_ids() {
        let mut s = scene("light_point(\"a\",pos=(1,2,3))");
        let mut aliases = BTreeMap::new();
        for i in 0..10 {
            let mut l = s.lights[0].clone();
            l.id = i.to_string();
            l.energy = i as f32;
            aliases.insert(l.id.clone(), "fill".into());
            s.lights.push(l);
        }
        assert!(GroupPlan::new(&s, &BTreeMap::new()).is_err());
        let p = GroupPlan::new(&s, &aliases).unwrap();
        assert_eq!(p.names, ["world", "emissive", "a", "fill"]);
        assert_eq!(p.indices.len(), 10);
        assert!(p.indices[1..].iter().all(|i| *i == 3));
        aliases.insert("a".into(), "world".into());
        assert!(GroupPlan::new(&s, &aliases).is_err());
    }

    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "requires an idle Metal ray-tracing GPU"]
    fn core_metal_replay() {
        use crate::metal_still::{fail_next_traces, SERIAL};
        let s = scene(include_str!("../../../bench/core/dial.nb"));
        let ev = neoblender_kernel::evaluate_frame(&s, 0.);
        let opts = PathTraceOptions {
            width: 192,
            height: 108,
            samples: 80,
            seed: 909,
            device: crate::RenderDevice::Gpu,
            denoise: true,
            ..Default::default()
        };
        let capture = || render_hdr(&s, &ev, &opts);
        SERIAL.set(true);
        let clean = capture().unwrap();
        SERIAL.set(false);
        fail_next_traces(1);
        let recovered = capture().unwrap();
        assert_eq!(recovered.stats.device, "metal");
        assert!(recovered.raw.iter().flatten().any(|x| *x > 0.1));
        assert_eq!(clean.raw, recovered.raw);
        assert_eq!(clean.normal, recovered.normal);
        assert_eq!(clean.albedo, recovered.albedo);
        assert_eq!(clean.depth, recovered.depth);
        assert_eq!(clean.groups, recovered.groups);
        assert_eq!(clean.beauty, recovered.beauty);
        fail_next_traces(2);
        assert!(capture().err().unwrap().contains("Metal retry failed"));
        let next = capture().unwrap();
        assert_eq!(next.stats.device, "metal");
        let error = clean
            .raw
            .iter()
            .flatten()
            .zip(next.raw.iter().flatten())
            .map(|(a, b)| (a - b).abs() / (1. + a.abs()))
            .fold(0f32, f32::max);
        eprintln!("clean vs serial max scaled raw error {error}");
        assert!(error < 0.001);
    }

    // An unoccluded sun and a black world. Scaling the scene and camera
    // together must not turn a flat surface into its own shadow caster.
    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "requires an idle Metal ray-tracing GPU"]
    fn core_metal_scale_invariance() {
        let mm = include_str!("../../../bench/core/precision.nb");
        let metres = include_str!("../../../bench/core/precision_m.nb");
        let capture = |src: &str| {
            let s = scene(src);
            let opts = PathTraceOptions {
                width: 192,
                height: 108,
                samples: 16,
                device: crate::RenderDevice::Gpu,
                denoise: false,
                ..Default::default()
            };
            let ev = neoblender_kernel::evaluate_frame(&s, 0.);
            render_hdr(&s, &ev, &opts).unwrap().raw
        };
        let a = capture(metres);
        let b = capture(mm);
        let mass: f64 = a.iter().flatten().map(|&x| f64::from(x)).sum();
        let delta: f64 = a
            .iter()
            .flatten()
            .zip(b.iter().flatten())
            .map(|(x, y)| f64::from((x - y).abs()))
            .sum();
        eprintln!("relative radiance difference {}", delta / mass);
        assert!(
            mass > 0. && delta / mass < 1e-3,
            "scale changed radiance by {}",
            delta / mass
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "requires an idle Metal ray-tracing GPU"]
    fn core_metal_groups_conserve_and_refit() {
        use crate::{render_pathtrace_with_stats, RenderDevice};
        let mut s = scene(include_str!("../../../bench/core/dial.nb"));
        let opts = PathTraceOptions {
            width: 128,
            height: 72,
            samples: 4,
            device: RenderDevice::Gpu,
            denoise: false,
            ..Default::default()
        };
        let aliases = BTreeMap::from([("key".into(), "softbox".into()), ("fill".into(), "softbox".into())]);
        let mut images = Vec::new();
        for i in 0..3 {
            s.objects.get_mut("knob").unwrap().transform.translation[0] = [0., 0.2, 0.][i];
            let ev = neoblender_kernel::evaluate_frame(&s, 0.);
            let hdr = render_hdr_grouped(&s, &ev, &opts, &aliases).unwrap();
            assert_eq!(hdr.groups.len(), 4);
            assert!(hdr.depth.iter().any(|v| *v > 0. && *v < 20.));
            assert!(hdr.groups.values().all(|g| g.iter().flatten().any(|&x| x > 0.)));
            let off = hdr.groups.keys().map(|n| (n.clone(), [0.; 3])).collect();
            let (zero, st) = hdr.relight(&off).unwrap();
            assert!(zero.iter().flatten().all(|&v| v == 0.));
            assert_eq!(st.trace_ms, 0.);
            assert_eq!(hdr.relight(&BTreeMap::new()).unwrap().0, hdr.raw);
            assert!(hdr.relight(&BTreeMap::from([("rim".into(), [f32::NAN; 3])])).is_err());
            assert!(hdr.relight(&BTreeMap::from([("missing".into(), [0.; 3])])).is_err());
            for (j, px) in hdr.raw.iter().enumerate() {
                for (c, &x) in px.iter().enumerate() {
                    let sum: f32 = hdr.groups.values().map(|g| g[j][c]).sum();
                    assert!((x - sum).abs() < 1e-4 * (1. + x.abs()));
                }
            }
            images.push(hdr.display(&hdr.beauty, &s, opts.view, opts.exposure).unwrap().rgba);
        }
        assert_ne!(images[0], images[1]);
        assert_eq!(images[0], images[2]);
        let ev = neoblender_kernel::evaluate_frame(&s, 0.);
        let (original, stats) = render_pathtrace_with_stats(&s, &ev, &opts);
        assert_eq!(stats.device, "metal");
        let mae = original
            .rgba
            .iter()
            .zip(&images[2])
            .map(|(a, b)| a.abs_diff(*b) as f32)
            .sum::<f32>()
            / original.rgba.len() as f32;
        assert!(mae < 0.1, "display MAE {mae}");
    }
}
