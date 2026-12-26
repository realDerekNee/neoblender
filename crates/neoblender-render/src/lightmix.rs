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

/// Names available to a grouped capture. Validate named edits before paying
/// for a trace. Inactive (zero-energy) lights have no radiance to reweight.
pub fn light_group_names(scene: &Scene, aliases: &BTreeMap<String, String>) -> Result<Vec<String>, String> {
    Ok(GroupPlan::new(scene, aliases)?.names)
}

/// Parse optional scalar or RGB multipliers from a JSON object. A malformed
/// edit must not silently reset a channel or apply the rest of the edit.
pub fn parse_light_gains(value: &serde_json::Value) -> Result<BTreeMap<String, [f32; 3]>, String> {
    let input = value.as_object().ok_or("gains must be an object")?;
    input
        .iter()
        .map(|(key, value)| {
            let number = |v: &serde_json::Value| {
                v.as_f64()
                    .filter(|x| (0.0..=f32::MAX as f64).contains(x))
                    .map(|x| x as f32)
                    .ok_or_else(|| format!("gains.{key}: expected a finite non-negative number or [r, g, b]"))
            };
            let gain = match value.as_array().map(|v| v.as_slice()) {
                Some([r, g, b]) => [number(r)?, number(g)?, number(b)?],
                _ => [number(value)?; 3],
            };
            Ok((key.clone(), gain))
        })
        .collect()
}

/// A fixed capture plus the most recent non-unit balance. A display-only
/// change then needs neither a full-frame copy nor another denoiser pass.
pub struct LightMixer {
    frame: HdrFrame,
    last: Option<(BTreeMap<String, [f32; 3]>, Vec<[f32; 3]>)>,
}

impl LightMixer {
    pub fn new(frame: HdrFrame) -> Self {
        Self { frame, last: None }
    }

    /// The original capture is immutable for the lifetime of the mixer.
    pub fn frame(&self) -> &HdrFrame {
        &self.frame
    }

    /// Display the balance with the original lens and bloom effects, even
    /// when the source scene is unavailable.
    pub fn image(
        &mut self,
        gains: &BTreeMap<String, [f32; 3]>,
        view: crate::ViewTransform,
        exposure: f32,
    ) -> Result<ImageBuffer, String> {
        self.resolve(None, gains, view, exposure)
    }

    /// Resolve the requested balance. Each call gives absolute multipliers
    /// relative to the captured lighting. Omitted groups have unit gain.
    pub fn display(
        &mut self,
        scene: &Scene,
        gains: &BTreeMap<String, [f32; 3]>,
        view: crate::ViewTransform,
        exposure: f32,
    ) -> Result<ImageBuffer, String> {
        self.resolve(Some(scene), gains, view, exposure)
    }

    fn resolve(
        &mut self,
        scene: Option<&Scene>,
        gains: &BTreeMap<String, [f32; 3]>,
        view: crate::ViewTransform,
        exposure: f32,
    ) -> Result<ImageBuffer, String> {
        if !exposure.is_finite() {
            return Err("invalid display input".into());
        }
        if gains.values().all(|v| *v == [1.; 3]) {
            if let Some(key) = gains.keys().find(|k| !self.frame.groups.contains_key(k.as_str())) {
                return Err(format!("unknown light group {key:?}"));
            }
            return self.frame.resolve(&self.frame.beauty, scene, view, exposure);
        }
        if self.last.as_ref().is_none_or(|(previous, _)| previous != gains) {
            let (color, _) = self.frame.relight(gains)?;
            self.last = Some((gains.clone(), color));
        }
        let (_, hdr) = self.last.as_ref().expect("balance just resolved");
        self.frame.resolve(hdr, scene, view, exposure)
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
    pub(crate) look: Option<neoblender_ir::LookSettings>,
    pub(crate) bloom: Option<neoblender_ir::BloomSettings>,
}

/// Capture up to eight active analytic light IDs plus world and emissive.
pub fn render_hdr(scene: &Scene, frame: &EvaluatedFrame, opts: &PathTraceOptions) -> Result<HdrFrame, String> {
    render_hdr_grouped(scene, frame, opts, &BTreeMap::new())
}

/// Capture a CPU or Metal still. A light id omitted from `aliases` is its own group.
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
    /// Capture parameters, including the initial display grade.
    pub fn options(&self) -> &PathTraceOptions {
        &self.opts
    }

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
        self.resolve(hdr, Some(scene), view, exposure)
    }

    fn resolve(
        &self,
        hdr: &[[f32; 3]],
        scene: Option<&Scene>,
        view: crate::ViewTransform,
        exposure: f32,
    ) -> Result<ImageBuffer, String> {
        if hdr.len() != self.width as usize * self.height as usize || !exposure.is_finite() {
            return Err("invalid display input".into());
        }
        let mut opts = self.opts.clone();
        opts.exposure = exposure;
        opts.view = view;
        let (look, bloom) = match scene {
            Some(s) => (&s.environment.look, &s.environment.bloom),
            None => (&self.look, &self.bloom),
        };
        let mut img = crate::pathtracer::display_hdr(&opts, hdr, bloom.as_ref());
        if let Some(look) = look {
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

    fn cpu_opts(n: u32) -> PathTraceOptions {
        PathTraceOptions {
            width: 61,
            height: 35,
            samples: n,
            device: crate::RenderDevice::Cpu,
            seed: 0x1234_5678_89ab_cdef,
            denoise: false,
            ..Default::default()
        }
    }

    fn assert_reconstruction(h: &HdrFrame) {
        assert_eq!(h.stats.device, "cpu");
        assert_eq!(h.raw.len(), (h.width * h.height) as usize);
        assert!(h.depth.iter().all(|d| d.is_finite() && *d >= 0. && *d <= 65000.1));
        for (i, px) in h.raw.iter().enumerate() {
            for (k, &v) in px.iter().enumerate() {
                let sum: f32 = h.groups.values().map(|group| group[i][k]).sum();
                assert!(
                    (sum - v).abs() < 2e-5 * (1. + v.abs()),
                    "pixel {i} channel {k} {sum} vs {v}"
                );
            }
        }
    }

    #[test]
    fn cpu_groups_match_full_trace_and_preserve_aliases() {
        let s = scene(include_str!("../../../bench/core/dial.nb"));
        let frame = neoblender_kernel::evaluate_frame(&s, 0.);
        let o = cpu_opts(7);
        let h = render_hdr(&s, &frame, &o).unwrap();
        assert_reconstruction(&h);
        assert_eq!(h.raw, h.beauty);
        assert!(h.depth.iter().any(|&d| d > 0. && d < 25.));
        assert!(h.groups.values().all(|v| v.iter().flatten().any(|&x| x > 0.)));
        assert_eq!(
            h.display(&h.beauty, &s, o.view, o.exposure).unwrap().rgba,
            crate::render_pathtrace(&s, &frame, &o).rgba
        );
        let aliases = BTreeMap::from([("key".into(), "box".into()), ("fill".into(), "box".into())]);
        let grouped = render_hdr_grouped(&s, &frame, &o, &aliases).unwrap();
        assert_eq!(grouped.raw, h.raw);
        assert_eq!(grouped.normal, h.normal);
        assert_eq!(grouped.albedo, h.albedo);
        assert_eq!(grouped.depth, h.depth);
        for name in ["world", "emissive", "rim"] {
            assert_eq!(grouped.groups[name], h.groups[name]);
        }
        for ((x, a), b) in grouped.groups["box"]
            .iter()
            .flatten()
            .zip(h.groups["key"].iter().flatten())
            .zip(h.groups["fill"].iter().flatten())
        {
            assert!((x - a - b).abs() < 2e-5 * (1. + x.abs()));
        }
        let mut gains: BTreeMap<_, _> = h.groups.keys().map(|k| (k.clone(), [0.; 3])).collect();
        assert!(h.relight(&gains).unwrap().0.iter().flatten().all(|&x| x == 0.));
        gains.insert("rim".into(), [1., 0., 0.5]);
        let (rim, stats) = h.relight(&gains).unwrap();
        assert_eq!(stats.trace_ms, 0.);
        for (i, c) in rim.iter().enumerate() {
            let x = h.groups["rim"][i];
            assert_eq!(*c, [x[0], 0., 0.5 * x[2]]);
        }
        assert_eq!(h.relight(&BTreeMap::new()).unwrap().0, h.raw);
        assert!(h.relight(&BTreeMap::from([("absent".into(), [0.; 3])])).is_err());
    }

    #[test]
    fn cpu_groups_account_for_adaptive_samples_volume_light_and_glass() {
        let mut s = scene(include_str!("../../../examples/02_studio_product_turntable.nb"));
        s.environment.fog_density = 0.06;
        s.environment.fog_color = [0.8, 0.9, 1.];
        s.environment.volume_bounces = 2;
        let frame = neoblender_kernel::evaluate_frame(&s, 17.);
        let mut o = cpu_opts(65);
        o.width = 39;
        o.height = 15;
        crate::adaptive::TEST_THRESHOLD.with(|t| t.set(Some(0.15)));
        let h = render_hdr(&s, &frame, &o).unwrap();
        let picture = crate::render_pathtrace(&s, &frame, &o);
        crate::adaptive::TEST_THRESHOLD.with(|t| t.set(None));
        assert_reconstruction(&h);
        assert_eq!(h.display(&h.raw, &s, o.view, o.exposure).unwrap().rgba, picture.rgba);
        assert!(h.groups["emissive"].iter().flatten().any(|&x| x > 0.));
    }

    #[test]
    fn mixer_reuses_a_balance_across_display_changes_and_rejected_edits() {
        use serde_json::json;
        let s = scene(include_str!("../../../bench/core/dial.nb"));
        let ev = neoblender_kernel::evaluate_frame(&s, 0.);
        let h = render_hdr(&s, &ev, &cpu_opts(2)).unwrap();
        let view = crate::ViewTransform::AgX;
        let gains = parse_light_gains(&json!({"world":0.25, "rim":[0.1,2,0]})).unwrap();
        let (mixed, _) = h.relight(&gains).unwrap();
        let mut m = LightMixer::new(h);
        let first = m.display(&s, &gains, view, 0.).unwrap();
        let ptr = m.last.as_ref().unwrap().1.as_ptr();
        for v in [
            json!(null),
            json!([]),
            json!({"sun":[1,true,1]}),
            json!({"rim":-1e-50}),
            json!({"rim":1e80}),
            json!({"key":[1,1]}),
        ] {
            assert!(parse_light_gains(&v).is_err());
        }
        for v in [1., 0.5, f32::INFINITY] {
            assert!(m
                .display(&s, &BTreeMap::from([("missing".into(), [v; 3])]), view, 0.)
                .is_err());
        }
        let original = m.display(&s, &BTreeMap::new(), view, 0.).unwrap();
        assert_ne!(original.rgba, first.rgba);
        let next = m.display(&s, &gains, view, 1.).unwrap();
        assert_eq!(next.rgba, m.frame().display(&mixed, &s, view, 1.).unwrap().rgba);
        assert_ne!(next.rgba, first.rgba);
        assert_eq!(ptr, m.last.as_ref().unwrap().1.as_ptr());
    }

    #[test]
    fn cpu_misses_and_camera_background_belong_to_world() {
        let mut s = scene("env(\"solid\", strength=0.5)");
        s.environment.camera_background = Some([0.125, 0.25, 0.5]);
        let frame = neoblender_kernel::evaluate_frame(&s, 0.);
        let h = render_hdr(&s, &frame, &cpu_opts(4)).unwrap();
        assert!(h.depth.iter().all(|&v| v == 65000.));
        assert!(h.groups["world"].iter().all(|&v| v == [0.125, 0.25, 0.5]));
        assert!(h.groups["emissive"].iter().all(|&v| v == [0.; 3]));
        assert_reconstruction(&h);
    }

    #[test]
    fn cpu_depth_skips_null_layers_and_counts_the_whole_camera_path() {
        let depth = |cover: &str, wall: &str| {
            let s = scene(&format!(
                r#"
{cover}
{wall}
cam("hero",pos=(0,-4,0),target=(0,0,0),lens=45)
"#
            ));
            let frame = neoblender_kernel::evaluate_frame(&s, 0.);
            render_hdr(&s, &frame, &cpu_opts(4)).unwrap().depth
        };
        let wall = "wall=box(10,.1,10)";
        let reference = depth("", wall);
        assert!(reference.iter().all(|&d| (3.94..5.).contains(&d)));
        for cover in [
            "cover=box(10,.1,10) | move(0,-2,0)\nray_visibility(\"cover\",camera=false)",
            "cover=box(10,.1,10) | move(0,-2,0) | mat(\"matte_white\",alpha=0)",
        ] {
            assert!(depth(cover, "").iter().all(|&d| d == 65000.));
            for (d, &expected) in depth(cover, wall).into_iter().zip(&reference) {
                assert!((d - expected).abs() < 1e-4, "{d} vs {expected}");
            }
        }
    }

    #[test]
    fn cpu_analytic_groups_follow_the_source_not_the_hit_or_light_order() {
        let mut s = scene(
            r#"
            env("solid", strength=0)
            floor = plane(30,30) | mat("matte_white", color=#ffffff, ior=1.0)
            light_area("red",pos=(-1,-1,3),target=(0,0,0),size=(1,1),energy=50,color=#ff0000)
            light_area("off",pos=(0,0,3),target=(0,0,0),size=(1,1),energy=10,color=#ffffff)
            light_area("blue",pos=(1,1,3),target=(0,0,0),size=(1,1),energy=50,color=#0000ff)
            cam("c",pos=(0,-3,4),target=(0,0,0),lens=50)
        "#,
        );
        s.lights[1].energy = 0.;
        for _ in 0..2 {
            let ev = neoblender_kernel::evaluate_frame(&s, 0.);
            let h = render_hdr(&s, &ev, &cpu_opts(16)).unwrap();
            assert_reconstruction(&h);
            assert!(!h.groups.contains_key("off"));
            for (name, channel) in [("red", 0), ("blue", 2)] {
                let v = &h.groups[name];
                assert!(v.iter().any(|p| p[channel] > 0.01));
                assert!(v
                    .iter()
                    .all(|p| p[(channel + 1) % 3] == 0. && p[(channel + 2) % 3] == 0.));
            }
            for name in ["world", "emissive"] {
                assert!(h.groups[name].iter().flatten().all(|&x| x == 0.));
            }
            s.lights.reverse();
        }
    }

    #[test]
    fn strict_trace_refuses_cpu() {
        let s = scene(include_str!("../../../bench/core/dial.nb"));
        let ev = neoblender_kernel::evaluate_frame(&s, 0.);
        let opts = PathTraceOptions {
            width: 8,
            height: 8,
            samples: 1,
            device: crate::RenderDevice::Cpu,
            ..Default::default()
        };
        assert!(crate::render_pathtrace_gpu_only(&s, &ev, &opts)
            .err()
            .unwrap()
            .contains("no compatible GPU"));
    }

    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "requires an idle Metal ray-tracing GPU"]
    fn metal_lightmix_camera_hidden_mirror_keeps_wall_guides_and_depth() {
        let opts = PathTraceOptions {
            width: 33,
            height: 25,
            samples: 4,
            device: crate::RenderDevice::Gpu,
            denoise: false,
            ..Default::default()
        };
        let capture = |wall: &str, cover: &str| {
            let s = scene(&format!(
                r##"env("solid",color=#000000,strength=0)
{wall}
{cover}
cam("hero",pos=(0,-4,0),target=(0,0,0),lens=45)
"##
            ));
            let ev = neoblender_kernel::evaluate_frame(&s, 0.);
            let hdr = render_hdr(&s, &ev, &opts).unwrap();
            assert_eq!(hdr.stats.device, "metal");
            hdr
        };
        let wall = r#"wall=box(10,.1,10) | mat("matte_white")"#;
        let cover = r#"cover=box(10,.1,10) | move(0,-2,0) | mat("mirror",roughness=.01)
ray_visibility("cover",camera=false)"#;
        let center = 12 * 33 + 16;
        let control = capture(wall, "");
        let hidden = capture(wall, cover);
        assert!((control.depth[center] - 3.95).abs() < 0.01);
        assert!(control.albedo[center][0] > 0.8 && control.normal[center][1] < -0.99);
        assert!((hidden.depth[center] - control.depth[center]).abs() < 0.005);
        for c in 0..3 {
            assert!((hidden.albedo[center][c] - control.albedo[center][c]).abs() < 0.005);
            assert!((hidden.normal[center][c] - control.normal[center][c]).abs() < 0.005);
        }
        // With nothing behind the two null intersections, keep the miss sentinel.
        let miss = capture("", cover);
        assert!(miss.depth[center] >= 64990.);
        assert_eq!(miss.albedo[center], [0.; 3]);
        assert_eq!(miss.normal[center], [0.; 3]);
    }

    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "requires an idle Metal ray-tracing GPU with NB_RENDER_CORE=1"]
    fn core_metal_sparse_fused() {
        use crate::adaptive::TEST_THRESHOLD;
        use crate::metal_still::{TEST_DENSE, TEST_PACKED, TEST_PREFIX};
        assert!(crate::renderer_core_enabled());
        let s = scene(include_str!("../../../bench/core/dial.nb"));
        let ev = neoblender_kernel::evaluate_frame(&s, 0.);
        let opts = PathTraceOptions {
            width: 385,
            height: 217,
            samples: 97,
            seed: 909,
            device: crate::RenderDevice::Gpu,
            denoise: false,
            ..Default::default()
        };
        let capture = |dense| {
            TEST_THRESHOLD.set(Some(0.01));
            TEST_PREFIX.set(Some(8));
            TEST_PACKED.set(false);
            TEST_DENSE.set(dense);
            let result = crate::render_pathtrace_gpu_only(&s, &ev, &opts);
            TEST_DENSE.set(false);
            TEST_PREFIX.set(None);
            TEST_THRESHOLD.set(None);
            let (image, stats) = result.unwrap();
            assert_eq!(stats.device, "metal");
            assert_eq!(TEST_PACKED.get(), !dense);
            image.rgba
        };
        let a = capture(true);
        let b = capture(false);
        assert!(a.chunks_exact(4).any(|x| x[0] > 64));
        assert_eq!(a.iter().zip(&b).filter(|(x, y)| x != y).count(), 0);
    }

    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "requires an idle Metal ray-tracing GPU with NB_RENDER_CORE=1"]
    fn core_metal_bands_odd_frame() {
        use crate::metal_still::TEST_BUDGET;
        assert!(crate::renderer_core_enabled());
        let s = scene(include_str!("../../../bench/core/dial.nb"));
        let ev = neoblender_kernel::evaluate_frame(&s, 0.);
        let opts = PathTraceOptions {
            width: 321,
            height: 181,
            samples: 17,
            seed: 211,
            device: crate::RenderDevice::Gpu,
            denoise: false,
            ..Default::default()
        };
        let capture = |budget| {
            TEST_BUDGET.set(Some(budget));
            let x = render_hdr(&s, &ev, &opts);
            TEST_BUDGET.set(None);
            x.unwrap()
        };
        let whole = capture(0);
        let sliced = capture(65_536);
        assert_eq!(whole.stats.device, "metal");
        assert!(whole.raw.iter().flatten().any(|v| *v > 0.1));
        assert!(whole.raw == sliced.raw);
        assert!(whole.albedo == sliced.albedo);
        assert!(whole.normal == sliced.normal);
        assert!(whole.depth == sliced.depth);
        assert!(whole.groups == sliced.groups);
    }

    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "requires an idle Metal ray-tracing GPU with NB_RENDER_CORE=1"]
    fn core_metal_checkpoint() {
        use crate::metal_still::{FAIL_AT, REPLAY_FROM, UNINTERRUPTED};
        assert!(crate::renderer_core_enabled());
        let s = scene(include_str!("../../../bench/core/dial.nb"));
        let ev = neoblender_kernel::evaluate_frame(&s, 0.);
        let opts = PathTraceOptions {
            width: 96,
            height: 64,
            samples: 1024,
            seed: 757,
            device: crate::RenderDevice::Gpu,
            denoise: false,
            ..Default::default()
        };
        let render = || {
            let (image, stats) = crate::render_pathtrace_gpu_only(&s, &ev, &opts).unwrap();
            assert_eq!(stats.device, "metal");
            assert!(image.rgba.chunks_exact(4).any(|p| p[0] > 64));
            image.rgba
        };
        UNINTERRUPTED.set(true);
        let continuous = render();
        UNINTERRUPTED.set(false);
        let clean = render();
        assert_eq!(continuous.iter().zip(&clean).filter(|(a, b)| a != b).count(), 0);
        REPLAY_FROM.set(None);
        // Two 256-spp snapshots completed before a failed trace.
        FAIL_AT.set(Some(512));
        let recovered = render();
        assert_eq!(REPLAY_FROM.get(), Some(512));
        let peak = clean.iter().zip(&recovered).map(|(a, b)| a.abs_diff(*b)).max().unwrap();
        eprintln!("checkpoint replay maximum channel error {peak}/255");
        assert!(peak <= 1);
        assert_eq!(render().iter().zip(&clean).filter(|(a, b)| a != b).count(), 0);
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

    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "requires an idle Metal ray-tracing GPU with NB_RENDER_CORE=1"]
    fn core_metal_replay_adaptive_glass() {
        use crate::adaptive::TEST_THRESHOLD;
        use crate::metal_still::{fail_next_traces, SERIAL};
        assert!(crate::renderer_core_enabled());
        let s = scene(include_str!("../../../bench/scenes/q02_caustics.nb"));
        let ev = neoblender_kernel::evaluate_frame(&s, 0.);
        let opts = PathTraceOptions {
            width: 185,
            height: 107,
            samples: 129,
            seed: 919,
            device: crate::RenderDevice::Gpu,
            denoise: false,
            ..Default::default()
        };
        let render = || {
            let (image, stats) = crate::render_pathtrace_with_stats(&s, &ev, &opts);
            assert_eq!(stats.device, "metal");
            assert!(image.rgba.chunks_exact(4).any(|p| p[0] > 64));
            image.rgba
        };
        TEST_THRESHOLD.set(Some(0.04));
        SERIAL.set(true);
        let clean = render();
        SERIAL.set(false);
        fail_next_traces(1);
        let replay = render();
        TEST_THRESHOLD.set(None);
        assert_eq!(clean.iter().zip(&replay).filter(|(a, b)| a != b).count(), 0);
    }

    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "requires an idle Metal ray-tracing GPU and Metal OIDN"]
    fn core_metal_quality_guide_reuse() {
        let s = scene(include_str!("../../../bench/core/dial.nb"));
        let ev = neoblender_kernel::evaluate_frame(&s, 0.);
        let opts = PathTraceOptions {
            width: 192,
            height: 108,
            samples: 8,
            seed: 613,
            device: crate::RenderDevice::Gpu,
            denoise: true,
            ..Default::default()
        };
        let mut frame = render_hdr(&s, &ev, &opts).unwrap();
        let a = BTreeMap::from([("key".into(), [1.3, 0.55, 0.3])]);
        let b = BTreeMap::from([("fill".into(), [0.5, 1.3, 0.8])]);
        let edit = |f: &HdrFrame, g| {
            let (image, stats) = f.relight_quality(g).unwrap();
            assert_eq!(stats.trace_ms, 0.);
            assert_eq!(stats.denoiser, "oidn-quality-metal");
            image
        };
        let original = edit(&frame, &a);
        let changed = edit(&frame, &b);
        let repeat = edit(&frame, &a);
        assert!(original != changed && original == repeat);
        assert_eq!(frame.relight(&b).unwrap().1.denoiser, "metal-nn");
        assert_eq!(frame.relight(&BTreeMap::new()).unwrap().0, frame.beauty);
        // Alter the public guide contents in place, preserving their addresses.
        let normal = frame.normal.clone();
        frame.normal.fill([0., 0., 0.]);
        assert!(original != edit(&frame, &a));
        frame.normal.copy_from_slice(&normal);
        assert!(original == edit(&frame, &a));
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
