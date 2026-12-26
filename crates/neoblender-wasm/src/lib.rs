//! WebAssembly bindings for NeoBlender: the `.nb` DSL (legacy `.hb` accepted), lint, `.glb` export, studio previews (quad /
//! single views / 3x3 filmstrip), SVG blueprints and, with the `pathtrace` feature, the CPU path tracer.
//!
//! The bindings share the native CLI's renderers. Math libraries, denoisers and display tables can
//! affect pixel parity. Not available on wasm: OIDN (dlopen), ffmpeg video
//! (subprocess), the Blender bridge (Unix socket + subprocess) and file import/export (no filesystem).
//!
//! The `core` module is plain Rust (`Result<_, String>`) so it can be tested natively; the
//! `#[wasm_bindgen]` layer below only converts errors and names.

use wasm_bindgen::prelude::*;

pub mod core {
    use neoblender_dsl::EditorSession;
    use neoblender_ir::{ExpectReport, SceneDiff, SceneSummary};
    use neoblender_kernel::evaluate_frame;
    use neoblender_render::{
        render_blueprint_svg, render_studio_sampled, render_timeline_filmstrip, StudioOptions, StudioSamples,
        StudioView,
    };
    use serde_json::json;

    #[test]
    fn glb_bakes_ik_without_replacing_the_live_tracks() {
        let mut core = Core::new();
        core.eval(include_str!("../../../examples/03_robot_arm_ik.nb"), true)
            .unwrap();
        core.session.scene.timeline.end_frame = u32::MAX;
        assert!(core.glb().unwrap_err().contains("IK bake exceeds"));
        core.session.scene.timeline.end_frame = 60;
        let bytes = core.glb().unwrap();
        let n = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let doc: serde_json::Value = serde_json::from_slice(&bytes[20..20 + n]).unwrap();
        assert_eq!(doc["animations"][0]["channels"].as_array().unwrap().len(), 3);
        assert!(core
            .session
            .scene
            .animations
            .iter()
            .any(|t| matches!(t.channel, neoblender_ir::AnimChannel::IkTarget { .. })));
    }

    /// `--view` parsing, identical to `neoblender eval` (unknown names fall back to the quad sheet).
    pub fn parse_view(s: &str) -> StudioView {
        match s.to_ascii_lowercase().as_str() {
            "iso" => StudioView::Iso,
            "cam" | "camera" => StudioView::Camera,
            "front" => StudioView::Front,
            "right" => StudioView::Right,
            "left" => StudioView::Left,
            "back" => StudioView::Back,
            "top" => StudioView::Top,
            _ => StudioView::Quad,
        }
    }

    pub use neoblender_kernel::sample_timeline_frames;

    // Serialize directly into the response buffer. A serde_json::Value tree
    // duplicates every id, property and numeric field of large assemblies.
    #[derive(serde::Serialize)]
    struct Observation<'a> {
        summary: &'a SceneSummary,
        delta: SceneDiff,
        text: String,
        delta_text: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        expect: Option<ExpectReport>,
        #[serde(skip_serializing_if = "Option::is_none")]
        expect_text: Option<String>,
    }

    pub struct Core {
        pub session: EditorSession,
        pub summary: SceneSummary,
    }

    impl Default for Core {
        fn default() -> Self {
            Self::new()
        }
    }

    impl Core {
        pub fn new() -> Self {
            let session = EditorSession::new();
            let summary = SceneSummary::from_scene(&session.scene);
            Self { session, summary }
        }

        /// Evaluate a script (`reset = true` is what `neoblender eval` does). Returns
        /// `{"summary", "delta", "text", "delta_text"}` as JSON; `text` is what the CLI prints. A script with
        /// `expect(...)` lines adds `"expect"` (the report) and `"expect_text"` (the CLI's EXPECT lines).
        pub fn eval(&mut self, src: &str, reset: bool) -> Result<String, String> {
            self.eval_checked(src, reset, false)
        }

        pub fn eval_checked(&mut self, src: &str, reset: bool, guard: bool) -> Result<String, String> {
            self.eval_checked_at(src, reset, guard, None)
        }

        pub fn eval_checked_at(
            &mut self,
            src: &str,
            reset: bool,
            guard: bool,
            frame: Option<f64>,
        ) -> Result<String, String> {
            if frame.is_some_and(|f| !f.is_finite()) {
                return Err("frame must be finite".into());
            }
            let mut expectation = None;
            let mut pose = None;
            let (mut summary, diff) = self.session.eval_script_checked(src, reset, |pending| {
                pose = frame.map(|f| evaluate_frame(&pending.scene, f));
                expectation = match &pose {
                    Some(ev) => pending.verify_at(ev),
                    None => pending.verify_expectations(None),
                };
                if guard {
                    neoblender_dsl::require_expect(expectation.as_ref())?;
                }
                Ok(())
            })?;
            if let Some(ev) = pose {
                summary.set_frame_bounds(&ev);
            }
            self.response(summary, diff, expectation)
        }

        /// Report host changes or a rollback without running DSL or settling expectations.
        pub fn observe(&mut self, frame: Option<f64>) -> Result<String, String> {
            if frame.is_some_and(|f| !f.is_finite()) {
                return Err("frame must be finite".into());
            }
            let (mut summary, diff) = self.session.observe_delta();
            if let Some(f) = frame {
                summary.set_frame_bounds(&self.session.evaluate_frame(f));
            }
            self.response(summary, diff, None)
        }

        fn response(
            &mut self,
            summary: SceneSummary,
            diff: SceneDiff,
            expect: Option<ExpectReport>,
        ) -> Result<String, String> {
            self.summary = summary;
            let out = Observation {
                summary: &self.summary,
                text: self.summary.to_compact_text(),
                delta_text: diff.to_compact_text(&self.summary),
                delta: diff,
                expect_text: expect.as_ref().map(|rep| rep.to_compact_text()),
                expect,
            };
            serde_json::to_string(&out).map_err(|e| e.to_string())
        }

        pub(super) fn frame_or_start(&self, frame: Option<f64>) -> f64 {
            frame.unwrap_or(self.session.scene.timeline.start_frame as f64)
        }

        pub fn summary_json(&self) -> String {
            serde_json::to_string(&self.summary).unwrap_or_default()
        }

        pub fn summary_text(&self) -> String {
            self.summary.to_compact_text()
        }

        pub fn materials_json(&self) -> String {
            serde_json::to_string(&self.session.scene.materials).unwrap_or_default()
        }

        /// `{"clean", "text", "cli_text", "report"}`; `cli_text` is the CLI's `--lint` line(s) for the same size.
        pub fn lint_json(&self, width: Option<u32>, height: Option<u32>) -> String {
            self.lint_at(width, height, None)
        }

        pub fn lint_at(&self, width: Option<u32>, height: Option<u32>, frame: Option<f64>) -> String {
            // Framing for a width x height picture; without one, the CLI's default 800 x 600 (as `cli_text`).
            let (w, h) = (width.unwrap_or(800).max(1), height.unwrap_or(600).max(1));
            let pose = self.session.evaluate_frame(self.frame_or_start(frame));
            let lint = self.session.lint_at(&pose, true, w as f64 / h as f64);
            let text = lint.to_compact_text();
            let cli_text = if text.is_empty() {
                "LINT: CLEAN".to_string()
            } else {
                format!("LINT:\n{}", text)
            };
            json!({ "clean": text.is_empty(), "text": text, "cli_text": cli_text, "report": lint }).to_string()
        }

        pub fn glb(&self) -> Result<Vec<u8>, String> {
            self.glb_with_materials(None)
        }

        pub fn glb_with_materials(&self, size: Option<u32>) -> Result<Vec<u8>, String> {
            let mut ready = neoblender_kernel::try_scene_for_glb(&self.session.scene)?;
            if let Some(n) = size {
                ready = neoblender_render::bake::materials(ready, n)?;
            }
            neoblender_export::export_glb_bytes(&ready)
        }

        /// `neoblender eval --render out.png --view <view> -W <width> -H <height> [--frame f]`.
        pub fn render_studio_png(&self, width: u32, height: u32, view: &str, frame: Option<f64>) -> Vec<u8> {
            self.studio_sampled(width, height, view, frame, StudioSamples::One)
        }

        pub(super) fn studio_sampled(
            &self,
            width: u32,
            height: u32,
            view: &str,
            frame: Option<f64>,
            samples: StudioSamples,
        ) -> Vec<u8> {
            let scene = &self.session.scene;
            let ev = self.session.evaluate_frame(self.frame_or_start(frame));
            let opts = StudioOptions {
                width,
                height,
                view: parse_view(view),
                ..StudioOptions::default()
            };
            render_studio_sampled(scene, &ev, &opts, samples).encode_png()
        }

        /// `neoblender eval --filmstrip out.png -W <width> -H <height>`: 3x3 cells of (width/3, height/3), min 200x150.
        pub fn render_filmstrip_png(&self, width: u32, height: u32) -> Vec<u8> {
            self.filmstrip_sampled(width, height, StudioSamples::One)
        }

        pub(super) fn filmstrip_sampled(&self, width: u32, height: u32, samples: StudioSamples) -> Vec<u8> {
            let scene = &self.session.scene;
            render_timeline_filmstrip(scene, (width / 3).max(200), (height / 3).max(150), samples).encode_png()
        }

        /// `neoblender eval --draw out.svg [--frame f]` (fixed 1200x900 sheet, like the CLI).
        pub fn blueprint_svg(&self, frame: Option<f64>) -> String {
            let scene = &self.session.scene;
            let ev = self.session.evaluate_frame(self.frame_or_start(frame));
            render_blueprint_svg(scene, &ev, 1200, 900)
        }

        /// `neoblender eval --pathtrace out.png`. Single-threaded on wasm; denoiser is A-Trous (no OIDN), AgX is
        /// the analytic fit unless Blender's LUT is found on disk (never on wasm).
        /// Returns (png, trace_ms, denoise_ms, denoiser).
        #[cfg(feature = "pathtrace")]
        #[allow(clippy::too_many_arguments)]
        pub fn render_pathtrace_png(
            &self,
            width: u32,
            height: u32,
            samples: u32,
            frame: Option<f64>,
            denoise: bool,
            look: &str,
            exposure: f32,
        ) -> Result<(Vec<u8>, f64, f64, &'static str), String> {
            self.render_pathtrace_budget_png(
                width,
                height,
                samples,
                frame,
                denoise,
                look,
                exposure,
                samples,
                None,
                neoblender_render::FilmBackground::Scene,
            )
        }

        #[cfg(feature = "pathtrace")]
        #[allow(clippy::too_many_arguments)]
        pub(super) fn render_pathtrace_budget_png(
            &self,
            width: u32,
            height: u32,
            samples: u32,
            frame: Option<f64>,
            denoise: bool,
            look: &str,
            exposure: f32,
            glass_samples: u32,
            seed: Option<u32>,
            background: neoblender_render::FilmBackground,
        ) -> Result<(Vec<u8>, f64, f64, &'static str), String> {
            use neoblender_render::{PathTraceOptions, ViewTransform};
            let glass_samples = super::glass_budget(samples, glass_samples)?;
            let view = ViewTransform::from_str_loose(look).ok_or_else(|| format!("unknown view transform '{look}'"))?;
            let scene = &self.session.scene;
            let ev = self.session.evaluate_frame(self.frame_or_start(frame));
            let opts = PathTraceOptions {
                width,
                height,
                samples,
                glass_samples,
                seed: seed.map_or_else(|| PathTraceOptions::default().seed, u64::from),
                denoise,
                view,
                exposure,
                ..PathTraceOptions::default()
            };
            let (img, st) = background.render(scene, &ev, &opts)?;
            Ok((img.encode_png(), st.trace_ms, st.denoise_ms, st.denoiser))
        }
    }
}

// ---------------------------------------------------------------------------------------------
// JS bindings
// ---------------------------------------------------------------------------------------------

thread_local! {
    static LAST_PANIC: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
}

/// Installs a panic hook that records the message: with `panic = "abort"` a Rust panic surfaces in JS
/// as `RuntimeError: unreachable`, and `lastPanic()` tells the caller what actually went wrong.
#[wasm_bindgen(start)]
fn start() {
    std::panic::set_hook(Box::new(|info| {
        let msg = info.to_string();
        LAST_PANIC.with(|p| *p.borrow_mut() = msg);
    }));
}

/// Message of the last Rust panic (empty if none).
#[wasm_bindgen(js_name = lastPanic)]
pub fn last_panic() -> String {
    LAST_PANIC.with(|p| p.borrow().clone())
}

/// Engine version (same as `hb --version`).
#[wasm_bindgen]
pub fn version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

/// Optional capabilities compiled into this build, as a JSON array.
#[wasm_bindgen]
pub fn features() -> String {
    let mut f = vec!["eval", "lint", "glb", "studio", "filmstrip", "svg", "images"];
    if cfg!(feature = "pathtrace") {
        f.extend([
            "pathtrace",
            "glass-samples",
            "pathtrace-seed",
            "transparent-film",
            "contact-shadow",
        ]);
        if cfg!(target_arch = "wasm32") {
            f.push("agx-lut");
        }
    }
    serde_json::to_string(&f).unwrap_or_default()
}

/// Change the display table without mutating the stored linear film.
#[cfg(all(feature = "pathtrace", target_arch = "wasm32"))]
#[wasm_bindgen(js_name = setAgxLut)]
pub fn set_agx_lut(source: &[u8]) -> Result<String, JsError> {
    neoblender_render::tonemap::set_agx_lut(Some(source)).map_err(|e| JsError::new(&e))?;
    Ok(agx_profile())
}

#[cfg(all(feature = "pathtrace", target_arch = "wasm32"))]
#[wasm_bindgen(js_name = clearAgxLut)]
pub fn clear_agx_lut() -> Result<String, JsError> {
    neoblender_render::tonemap::set_agx_lut(None).map_err(|e| JsError::new(&e))?;
    Ok(agx_profile())
}

#[cfg(all(feature = "pathtrace", target_arch = "wasm32"))]
#[wasm_bindgen(js_name = agxProfile)]
pub fn agx_profile() -> String {
    neoblender_render::tonemap::agx_profile(neoblender_render::ViewTransform::AgX)
        .expect("AgX always has a display profile")
}

#[cfg(feature = "pathtrace")]
fn glass_budget(samples: u32, glass_samples: u32) -> Result<u32, &'static str> {
    if samples == 0 || glass_samples < samples {
        return Err("samples must be positive and glassSamples must be at least samples");
    }
    Ok(if glass_samples == samples { 0 } else { glass_samples })
}

/// A modeling session (one scene). `eval(src, true)` matches `neoblender eval`; `eval(src, false)` applies
/// the script incrementally onto the current scene (MCP `reset: false`).
#[wasm_bindgen]
pub struct Session {
    core: core::Core,
}

impl Default for Session {
    fn default() -> Self {
        Self::new()
    }
}

#[wasm_bindgen]
impl Session {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Session {
        Session {
            core: core::Core::new(),
        }
    }

    /// Register unpremultiplied RGBA8 for a material in this session only.
    #[wasm_bindgen(js_name = addImage)]
    pub fn add_image(&mut self, name: &str, width: u32, height: u32, rgba: Vec<u8>) -> Result<(), JsError> {
        self.core
            .session
            .scene
            .images
            .insert(name, width, height, rgba)
            .map_err(|e| JsError::new(&e))
    }

    /// Release idle image bindings. A reset followed by this call leaves named snapshots intact.
    #[wasm_bindgen(js_name = clearImages)]
    pub fn clear_images(&mut self) -> Result<(), JsError> {
        let scene = &mut self.core.session.scene;
        if scene.image_maps().any(|m| scene.images.get(&m.path).is_some()) {
            return Err(JsError::new(
                "images are still referenced, reset with eval('') before clearImages()",
            ));
        }
        scene.images = neoblender_ir::SceneImages::default();
        Ok(())
    }

    /// Evaluate DSL. Returns JSON `{summary, delta, text, delta_text}`; throws with the CLI's error text.
    pub fn eval(&mut self, src: &str, reset: bool) -> Result<String, JsError> {
        self.core.eval(src, reset).map_err(|e| JsError::new(&e))
    }

    /// Require passing expect checks. Preserve the last accepted scene on failure.
    #[wasm_bindgen(js_name = evalGuarded)]
    pub fn eval_guarded(&mut self, src: &str, reset: bool) -> Result<String, JsError> {
        self.core.eval_checked(src, reset, true).map_err(|e| JsError::new(&e))
    }

    /// Select the still used for summary bounds and checks without a declared frame.
    #[wasm_bindgen(js_name = evalAt)]
    pub fn eval_at(&mut self, src: &str, reset: bool, guard: bool, frame: f64) -> Result<String, JsError> {
        self.core
            .eval_checked_at(src, reset, guard, Some(frame))
            .map_err(|e| JsError::new(&e))
    }

    /// Return the next edit delta without evaluating a script.
    pub fn observe(&mut self, frame: Option<f64>) -> Result<String, JsError> {
        self.core.observe(frame).map_err(|e| JsError::new(&e))
    }

    #[wasm_bindgen(js_name = summaryJson)]
    pub fn summary_json(&self) -> String {
        self.core.summary_json()
    }

    #[wasm_bindgen(js_name = summaryText)]
    pub fn summary_text(&self) -> String {
        self.core.summary_text()
    }

    #[wasm_bindgen(js_name = materialsJson)]
    pub fn materials_json(&self) -> String {
        self.core.materials_json()
    }

    /// Lint JSON; framing is judged for a `width` x `height` picture (default 800 x 600, the CLI's).
    #[wasm_bindgen(js_name = lintJson)]
    pub fn lint_json(&self, width: Option<u32>, height: Option<u32>, frame: Option<f64>) -> Result<String, JsError> {
        if frame.is_some_and(|f| !f.is_finite()) {
            return Err(JsError::new("frame must be finite"));
        }
        Ok(self.core.lint_at(width, height, frame))
    }

    /// Binary glTF of the scene (byte-identical to `neoblender eval --out x.glb`).
    pub fn glb(&self) -> Result<Vec<u8>, JsError> {
        self.core.glb().map_err(|e| JsError::new(&e))
    }

    /// Bake DSL materials into embedded PNGs for other viewers.
    #[wasm_bindgen(js_name = glbBaked)]
    pub fn glb_baked(&self, size: u32) -> Result<Vec<u8>, JsError> {
        self.core.glb_with_materials(Some(size)).map_err(|e| JsError::new(&e))
    }

    /// Studio preview PNG. `view`: quad | iso | cam | front | right | left | back | top.
    #[wasm_bindgen(js_name = renderStudio)]
    pub fn render_studio(
        &self,
        width: u32,
        height: u32,
        view: &str,
        frame: Option<f64>,
        samples: Option<u32>,
    ) -> Result<Vec<u8>, JsError> {
        if frame.is_some_and(|f| !f.is_finite()) {
            return Err(JsError::new("frame must be finite"));
        }
        let samples = neoblender_render::StudioSamples::try_from(samples.unwrap_or(1)).map_err(JsError::new)?;
        Ok(self.core.studio_sampled(width, height, view, frame, samples))
    }

    /// 3x3 animation filmstrip PNG (`width`/`height` as passed to the CLI's -W/-H).
    #[wasm_bindgen(js_name = renderFilmstrip)]
    pub fn render_filmstrip(&self, width: u32, height: u32, samples: Option<u32>) -> Result<Vec<u8>, JsError> {
        let samples = neoblender_render::StudioSamples::try_from(samples.unwrap_or(1)).map_err(JsError::new)?;
        Ok(self.core.filmstrip_sampled(width, height, samples))
    }

    /// Dimensioned 4-view SVG blueprint.
    #[wasm_bindgen(js_name = blueprintSvg)]
    pub fn blueprint_svg(&self, frame: Option<f64>) -> String {
        self.core.blueprint_svg(frame)
    }

    /// Path-traced PNG. Stats of the last call are in `lastPathtraceStats()`.
    #[cfg(feature = "pathtrace")]
    #[wasm_bindgen(js_name = renderPathtrace)]
    #[allow(clippy::too_many_arguments)]
    pub fn render_pathtrace(
        &mut self,
        width: u32,
        height: u32,
        samples: u32,
        frame: Option<f64>,
        denoise: bool,
        look: &str,
        exposure: f32,
    ) -> Result<Vec<u8>, JsError> {
        self.render_pathtrace_glass(width, height, samples, frame, denoise, look, exposure, samples)
    }

    /// The native CLI inherits each missing display option independently from shot(...).
    #[cfg(feature = "pathtrace")]
    #[wasm_bindgen(js_name = displayLook)]
    pub fn display_look(&self) -> String {
        self.scene_view().name().into()
    }

    #[cfg(feature = "pathtrace")]
    #[wasm_bindgen(js_name = displayExposure)]
    pub fn display_exposure(&self) -> f32 {
        self.core
            .session
            .scene
            .environment
            .grade
            .as_ref()
            .and_then(|g| g.exposure)
            .unwrap_or(0.)
    }

    /// Trace with a second total sample count on directly visible glass.
    #[cfg(feature = "pathtrace")]
    #[wasm_bindgen(js_name = renderPathtraceGlass)]
    #[allow(clippy::too_many_arguments)]
    pub fn render_pathtrace_glass(
        &mut self,
        width: u32,
        height: u32,
        samples: u32,
        frame: Option<f64>,
        denoise: bool,
        look: &str,
        exposure: f32,
        glass_samples: u32,
    ) -> Result<Vec<u8>, JsError> {
        self.render_pathtrace_seeded(
            width,
            height,
            samples,
            frame,
            denoise,
            look,
            exposure,
            glass_samples,
            None,
        )
    }

    /// Set the sample pattern explicitly without changing the original bindings.
    #[cfg(feature = "pathtrace")]
    #[wasm_bindgen(js_name = renderPathtraceSeeded)]
    #[allow(clippy::too_many_arguments)]
    pub fn render_pathtrace_seeded(
        &mut self,
        width: u32,
        height: u32,
        samples: u32,
        frame: Option<f64>,
        denoise: bool,
        look: &str,
        exposure: f32,
        glass_samples: u32,
        seed: Option<u32>,
    ) -> Result<Vec<u8>, JsError> {
        self.render_pathtrace_film(
            width,
            height,
            samples,
            frame,
            denoise,
            look,
            exposure,
            glass_samples,
            seed,
            false,
        )
    }

    /// Trace an RGBA still. Keep all earlier WASM entry points and calling conventions.
    #[cfg(feature = "pathtrace")]
    #[wasm_bindgen(js_name = renderPathtraceFilm)]
    #[allow(clippy::too_many_arguments)]
    pub fn render_pathtrace_film(
        &mut self,
        width: u32,
        height: u32,
        samples: u32,
        frame: Option<f64>,
        denoise: bool,
        look: &str,
        exposure: f32,
        glass_samples: u32,
        seed: Option<u32>,
        transparent: bool,
    ) -> Result<Vec<u8>, JsError> {
        use neoblender_render::FilmBackground;
        let background = if transparent {
            FilmBackground::Transparent
        } else {
            FilmBackground::Scene
        };
        self.trace_film(
            width,
            height,
            samples,
            frame,
            denoise,
            look,
            exposure,
            glass_samples,
            seed,
            background,
        )
    }

    /// A transparent still with ambient occlusion on a virtual XY plane.
    #[cfg(feature = "pathtrace")]
    #[wasm_bindgen(js_name = renderPathtraceContact)]
    #[allow(clippy::too_many_arguments)]
    pub fn render_pathtrace_contact(
        &mut self,
        width: u32,
        height: u32,
        samples: u32,
        frame: Option<f64>,
        denoise: bool,
        look: &str,
        exposure: f32,
        glass_samples: u32,
        seed: Option<u32>,
        z: f64,
        radius: f64,
        opacity: f64,
    ) -> Result<Vec<u8>, JsError> {
        use neoblender_render::{ContactShadow, FilmBackground};
        if !(0.0..=1.0).contains(&opacity) {
            return Err(JsError::new("contact shadow opacity must be in 0..=1"));
        }
        let plane = ContactShadow::new(z as f32, radius as f32, opacity as f32).map_err(|e| JsError::new(&e))?;
        self.trace_film(
            width,
            height,
            samples,
            frame,
            denoise,
            look,
            exposure,
            glass_samples,
            seed,
            FilmBackground::Contact(plane),
        )
    }

    /// Capture an independent, scene-linear frame for repeated lighting edits.
    #[cfg(feature = "pathtrace")]
    #[wasm_bindgen(js_name = captureLightMix)]
    #[allow(clippy::too_many_arguments)]
    pub fn capture_light_mix(
        &self,
        width: u32,
        height: u32,
        samples: u32,
        frame: Option<f64>,
        max_bounces: u32,
        seed: u32,
        denoise: bool,
        aliases_json: &str,
    ) -> Result<LightMix, JsError> {
        self.capture_light_mix_glass(
            width,
            height,
            samples,
            frame,
            max_bounces,
            seed,
            denoise,
            aliases_json,
            samples,
        )
    }

    /// Capture a LightMix frame with a second total count for visible glass.
    #[cfg(feature = "pathtrace")]
    #[wasm_bindgen(js_name = captureLightMixGlass)]
    #[allow(clippy::too_many_arguments)]
    pub fn capture_light_mix_glass(
        &self,
        width: u32,
        height: u32,
        samples: u32,
        frame: Option<f64>,
        max_bounces: u32,
        seed: u32,
        denoise: bool,
        aliases_json: &str,
        glass_samples: u32,
    ) -> Result<LightMix, JsError> {
        use neoblender_render::{render_hdr_grouped, PathTraceOptions, RenderDevice};
        let scene = &self.core.session.scene;
        let frame = self.core.frame_or_start(frame);
        if !frame.is_finite() || width == 0 || height == 0 || samples == 0 {
            return Err(JsError::new("invalid LightMix frame, dimensions or samples"));
        }
        let glass_samples = glass_budget(samples, glass_samples).map_err(JsError::new)?;
        let aliases = serde_json::from_str(aliases_json)
            .map_err(|_| JsError::new("aliases must map light names to group names"))?;
        let exposure = self.display_exposure();
        if !exposure.is_finite() {
            return Err(JsError::new("exposure must be finite in f32"));
        }
        let ev = neoblender_kernel::evaluate_frame(scene, frame);
        let opts = PathTraceOptions {
            width,
            height,
            samples,
            glass_samples,
            denoise,
            max_bounces,
            seed: u64::from(seed),
            device: RenderDevice::Cpu,
            view: self.scene_view(),
            exposure,
            ..Default::default()
        };
        let hdr = render_hdr_grouped(scene, &ev, &opts, &aliases).map_err(|e| JsError::new(&e))?;
        Ok(LightMix {
            mixer: neoblender_render::LightMixer::new(hdr),
        })
    }

    /// Start a progressive preview of the selected frame in the scene camera.
    #[cfg(feature = "pathtrace")]
    #[wasm_bindgen(js_name = createPreview)]
    pub fn create_preview(
        &self,
        width: u32,
        height: u32,
        frame: Option<f64>,
        max_bounces: u32,
        seed: u32,
        denoise: bool,
    ) -> Result<Preview, JsError> {
        let scene = &self.core.session.scene;
        let frame = self.core.frame_or_start(frame);
        if !frame.is_finite() {
            return Err(JsError::new("frame must be finite"));
        }
        let ev = neoblender_kernel::evaluate_frame(scene, frame);
        let pixel_limit = Preview::pixel_limit(denoise && width >= 4 && height >= 4);
        Preview::check_size(width, height, pixel_limit)?;
        let inner = neoblender_render::CpuPreview::new(scene, &ev, width, height, max_bounces, seed, denoise)
            .map_err(|e| JsError::new(&e))?;
        Ok(Preview { inner, pixel_limit })
    }

    #[wasm_bindgen(js_name = listSnapshots)]
    pub fn list_snapshots(&self) -> Vec<String> {
        self.core.session.list_snapshots()
    }

    #[wasm_bindgen(js_name = deleteSnapshot)]
    pub fn delete_snapshot(&mut self, name: &str) -> bool {
        self.core.session.remove_snapshot(name)
    }

    pub fn snapshot(&mut self, name: &str) {
        self.core.session.snapshot(name);
    }

    pub fn rollback(&mut self, name: &str) -> Result<(), JsError> {
        self.core.session.rollback(name).map_err(|e| JsError::new(&e))?;
        self.core.summary = self.core.session.summary();
        Ok(())
    }
}

#[cfg(feature = "pathtrace")]
impl Session {
    fn scene_view(&self) -> neoblender_render::ViewTransform {
        self.core
            .session
            .scene
            .environment
            .grade
            .as_ref()
            .and_then(|g| g.view.as_deref())
            .and_then(neoblender_render::ViewTransform::from_str_loose)
            .unwrap_or_default()
    }

    #[allow(clippy::too_many_arguments)]
    fn trace_film(
        &self,
        width: u32,
        height: u32,
        samples: u32,
        frame: Option<f64>,
        denoise: bool,
        look: &str,
        exposure: f32,
        glass_samples: u32,
        seed: Option<u32>,
        background: neoblender_render::FilmBackground,
    ) -> Result<Vec<u8>, JsError> {
        let (png, trace_ms, denoise_ms, denoiser) = self
            .core
            .render_pathtrace_budget_png(
                width,
                height,
                samples,
                frame,
                denoise,
                look,
                exposure,
                glass_samples,
                seed,
                background,
            )
            .map_err(|e| JsError::new(&e))?;
        PT_STATS.with(|s| {
            let mut stats = serde_json::json!({
                "trace_ms": trace_ms, "denoise_ms": denoise_ms, "denoiser": denoiser
            });
            if background.is_transparent() {
                stats["transparent"] = true.into();
            }
            if let Some(plane) = background.contact_shadow() {
                stats["contact_shadow"] = serde_json::json!(plane);
            }
            if let Some(seed) = seed {
                stats["seed"] = seed.into();
            }
            if glass_samples > samples {
                stats["requested_spp"] = samples.into();
                stats["requested_glass_spp"] = glass_samples.into();
            }
            *s.borrow_mut() = stats.to_string()
        });
        Ok(png)
    }
}

#[cfg(feature = "pathtrace")]
thread_local! {
    static PT_STATS: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
}

/// JSON `{trace_ms, denoise_ms, denoiser}` of the last `renderPathtrace` call.
#[cfg(feature = "pathtrace")]
#[wasm_bindgen(js_name = lastPathtraceStats)]
pub fn last_pathtrace_stats() -> String {
    PT_STATS.with(|s| s.borrow().clone())
}

// ---------------------------------------------------------------------------------------------
// Progressive path tracing for interactive viewers
// ---------------------------------------------------------------------------------------------

/// Reopen a standalone NeoBlender EXR without the original scene.
#[cfg(feature = "pathtrace")]
#[wasm_bindgen(js_name = openLightMix)]
pub fn open_light_mix(bytes: &[u8]) -> Result<LightMix, JsError> {
    let hdr = neoblender_render::HdrFrame::read_exr_with_limit(std::io::Cursor::new(bytes), 512 << 20)
        .map_err(|e| JsError::new(&e.to_string()))?;
    Ok(LightMix {
        mixer: neoblender_render::LightMixer::new(hdr),
    })
}

/// Per-light HDR contributions of one captured camera frame.
#[cfg(feature = "pathtrace")]
#[wasm_bindgen]
pub struct LightMix {
    mixer: neoblender_render::LightMixer,
}

#[cfg(feature = "pathtrace")]
impl LightMix {
    fn export_exr(&self, zip: bool) -> Result<Vec<u8>, JsError> {
        let frame = self.mixer.frame();
        let size = u64::from(frame.height) * (16 + u64::from(frame.width) * (52 + 12 * frame.groups.len() as u64));
        if size > 512 << 20 {
            return Err(JsError::new("LightMix EXR exceeds the 512 MiB web limit"));
        }
        let mut bytes = Vec::with_capacity(if zip {
            (size as usize).min(4 << 20)
        } else {
            size as usize + 4096
        });
        if zip {
            frame.write_exr_zip(std::io::Cursor::new(&mut bytes))
        } else {
            frame.write_exr(&mut bytes)
        }
        .map_err(|e| JsError::new(&e.to_string()))?;
        if bytes.len() > 512 << 20 {
            return Err(JsError::new("LightMix EXR exceeds the 512 MiB web limit"));
        }
        Ok(bytes)
    }

    fn image(&mut self, gains: &str, look: &str, exposure: f32) -> Result<neoblender_render::ImageBuffer, JsError> {
        let view = neoblender_render::ViewTransform::from_str_loose(look)
            .ok_or_else(|| JsError::new(&format!("unknown view transform '{look}'")))?;
        let value = serde_json::from_str(gains).map_err(|_| JsError::new("invalid gains"))?;
        let gains = neoblender_render::parse_light_gains(&value).map_err(|e| JsError::new(&e))?;
        self.mixer.image(&gains, view, exposure).map_err(|e| JsError::new(&e))
    }
}

#[cfg(feature = "pathtrace")]
#[wasm_bindgen]
impl LightMix {
    #[wasm_bindgen(getter)]
    pub fn settings(&self) -> String {
        let opts = self.mixer.frame().options();
        let mut settings = serde_json::json!({"width":opts.width, "height":opts.height, "samples":opts.samples,
            "look":opts.view.name(), "exposure":opts.exposure, "denoise":opts.denoise});
        // Native EXRs may contain a full u64. Never round its value
        // through JSON.parse or imply that a JS renderer can accept it.
        if let Ok(seed) = u32::try_from(opts.seed) {
            settings["seed"] = seed.into();
        } else {
            settings["seed64"] = opts.seed.to_string().into();
        }
        if opts.glass_samples > opts.samples {
            settings["glassSamples"] = opts.glass_samples.into();
        }
        settings.to_string()
    }

    /// The original capture, independent of the last previewed balance.
    pub fn exr(&self) -> Result<Vec<u8>, JsError> {
        self.export_exr(false)
    }

    /// As [Self::exr], with lossless ZIP compression.
    #[wasm_bindgen(js_name = exrZip)]
    pub fn exr_zip(&self) -> Result<Vec<u8>, JsError> {
        self.export_exr(true)
    }

    #[wasm_bindgen(getter)]
    pub fn groups(&self) -> Vec<String> {
        self.mixer.frame().groups.keys().cloned().collect()
    }
    /// Return a copy, so JS owns the pixels even across wasm memory growth.
    pub fn layer(&self, name: &str) -> Result<Vec<f32>, JsError> {
        self.mixer
            .frame()
            .groups
            .get(name)
            .map(|layer| layer.as_flattened().to_vec())
            .ok_or_else(|| JsError::new(&format!("unknown light group '{name}'")))
    }
    pub fn rgba(&mut self, gains: &str, look: &str, exposure: f32) -> Result<Vec<u8>, JsError> {
        Ok(self.image(gains, look, exposure)?.rgba)
    }
    pub fn png(&mut self, gains: &str, look: &str, exposure: f32) -> Result<Vec<u8>, JsError> {
        Ok(self.image(gains, look, exposure)?.encode_png())
    }
}

/// A fixed scene snapshot with a running linear film. No scene or camera
/// data needs to cross the JS boundary between sample passes.
#[cfg(feature = "pathtrace")]
#[wasm_bindgen]
pub struct Preview {
    inner: neoblender_render::CpuPreview,
    pixel_limit: u64,
}

#[cfg(feature = "pathtrace")]
impl Preview {
    // The linear address space and the size of one Rust allocation have
    // separate limits. With guides the eight RGB float planes also need
    // a fixed-guide mask and a lens radius. Disabling the filter retains the guides.
    fn pixel_limit(guides: bool) -> u64 {
        let stride = if guides { 8 * 12 + 2 } else { 2 * 12 };
        (u32::MAX as u64 / stride).min(i32::MAX as u64 / 36)
    }

    fn check_size(width: u32, height: u32, limit: u64) -> Result<(), JsError> {
        if u64::from(width) * u64::from(height) > limit {
            return Err(JsError::new("image dimensions exceed WASM32 memory"));
        }
        Ok(())
    }

    fn image(&mut self, look: &str, exposure: f32) -> Result<neoblender_render::ImageBuffer, JsError> {
        let view = neoblender_render::ViewTransform::from_str_loose(look)
            .ok_or_else(|| JsError::new(&format!("unknown view transform '{look}'")))?;
        self.inner.image(view, exposure).map_err(|e| JsError::new(&e))
    }
}

#[cfg(feature = "pathtrace")]
#[wasm_bindgen]
impl Preview {
    #[wasm_bindgen(getter)]
    pub fn samples(&self) -> u32 {
        self.inner.samples()
    }

    /// Pixels completed so far in the in-progress pass.
    #[wasm_bindgen(getter, js_name = partialPixels)]
    pub fn partial_pixels(&self) -> u32 {
        self.inner.partial_pixels()
    }

    /// Timeline position of the selected camera.
    #[wasm_bindgen(getter)]
    pub fn frame(&self) -> f64 {
        self.inner.frame()
    }

    #[wasm_bindgen(getter, js_name = canSetFrame)]
    pub fn can_set_frame(&self) -> bool {
        self.inner.can_set_frame()
    }

    /// Seek the snapshot's camera animation, including its depth of field.
    #[wasm_bindgen(js_name = setFrame)]
    pub fn set_frame(&mut self, frame: f64) -> Result<bool, JsError> {
        self.inner.set_frame(frame).map_err(|e| JsError::new(&e))
    }

    /// Reproject this camera at a different resolution on the same prepared scene.
    pub fn resize(&mut self, width: u32, height: u32) -> Result<bool, JsError> {
        Self::check_size(width, height, self.pixel_limit)?;
        self.inner.resize(width, height).map_err(|e| JsError::new(&e))
    }

    /// Distance in scene units and f-number, or an empty array for a pinhole.
    #[wasm_bindgen(getter)]
    pub fn focus(&self) -> Vec<f64> {
        self.inner.focus().map_or_else(Vec::new, |(d, f)| vec![d, f])
    }

    /// Evaluated position, target and up triples, then lens and sensor width (mm).
    #[wasm_bindgen(getter)]
    pub fn camera(&self) -> Vec<f64> {
        let camera = self.inner.camera();
        let mut values = Vec::with_capacity(11);
        values.extend(camera.position);
        values.extend(camera.target);
        values.extend(camera.up);
        values.extend([camera.lens_mm, camera.sensor_width_mm]);
        values
    }

    /// Update the camera on this snapshot. Omit the array to restore framing.
    #[wasm_bindgen(js_name = setCamera)]
    pub fn set_camera(&mut self, values: Option<Vec<f64>>) -> Result<bool, JsError> {
        let camera = match values.as_deref() {
            None => None,
            Some(&[x, y, z, tx, ty, tz, ux, uy, uz, lens_mm, sensor_width_mm]) => {
                Some(neoblender_render::PreviewCamera {
                    position: [x, y, z],
                    target: [tx, ty, tz],
                    up: [ux, uy, uz],
                    lens_mm,
                    sensor_width_mm,
                })
            }
            _ => return Err(JsError::new("setCamera needs 11 camera values")),
        };
        self.inner.set_camera(camera).map_err(|e| JsError::new(&e))
    }

    /// Axial distance in scene units at a top-left-origin pixel, or undefined for sky.
    #[wasm_bindgen(js_name = focusDistance)]
    pub fn focus_distance(&self, x: u32, y: u32) -> Result<Option<f32>, JsError> {
        self.inner.focus_distance(x, y).map_err(|e| JsError::new(&e))
    }

    /// Continuous coordinates on the image, normalized from the top left.
    #[wasm_bindgen(js_name = focusDistanceAt)]
    pub fn focus_distance_at(&self, u: f64, v: f64) -> Result<Option<f32>, JsError> {
        self.inner.focus_distance_at(u, v).map_err(|e| JsError::new(&e))
    }

    /// Supply both values to focus, or omit both to switch to a pinhole.
    #[wasm_bindgen(js_name = setFocus)]
    pub fn set_focus(&mut self, distance: Option<f64>, fstop: Option<f64>) -> Result<bool, JsError> {
        let dof = match (distance, fstop) {
            (Some(distance), Some(fstop)) => Some((distance, fstop)),
            (None, None) => None,
            _ => return Err(JsError::new("setFocus needs both distance and fstop")),
        };
        self.inner.set_focus(dof).map_err(|e| JsError::new(&e))
    }

    /// Trace up to max_pixels. Returns zero on reaching the next full pass.
    pub fn step(&mut self, max_pixels: u32) -> Result<u32, JsError> {
        self.inner.step(max_pixels).map_err(|e| JsError::new(&e))
    }

    /// Add this many samples per pixel, returning the cumulative count.
    pub fn advance(&mut self, samples: u32) -> Result<u32, JsError> {
        self.inner.advance(samples).map_err(|e| JsError::new(&e))
    }

    /// Re-resolve the current sample sums with a different filter.
    #[wasm_bindgen(js_name = setFilter)]
    pub fn set_filter(&mut self, mode: &str) -> Result<(), JsError> {
        use neoblender_render::PreviewFilter;
        let filter = match mode {
            "off" => PreviewFilter::Off,
            "atrous" => PreviewFilter::Atrous,
            "guided" => PreviewFilter::Guided,
            _ => return Err(JsError::new("unknown preview filter")),
        };
        self.inner.set_filter(filter).map_err(|e| JsError::new(&e))
    }

    /// Row-major, top-left RGBA8. Display changes leave the film untouched.
    pub fn rgba(&mut self, look: &str, exposure: f32) -> Result<Vec<u8>, JsError> {
        Ok(self.image(look, exposure)?.rgba)
    }

    pub fn png(&mut self, look: &str, exposure: f32) -> Result<Vec<u8>, JsError> {
        Ok(self.image(look, exposure)?.encode_png())
    }
}

/// A scene for progressive path tracing in a browser viewer. The viewer hands over what it already has in
/// memory: world-space triangles (NeoBlender Z-up, meters), materials as `neoblender_ir::Material` JSON
/// whose image maps name textures registered with `addImage`, and the world/lights as JSON. After
/// `prepare`, every `render` call traces more samples for a band of rows from the current camera; run one
/// tracer per Web Worker and give each a different band or sample range.
#[cfg(feature = "pathtrace")]
#[wasm_bindgen]
pub struct Tracer {
    scene: neoblender_ir::Scene,
    assets: neoblender_render::pathtracer::ProgressiveAssets,
    view: View,
    /// Lights kept out of glossy reflections (`setWorld` `hidden_in_glossy`).
    hidden_in_glossy: Vec<String>,
}

#[cfg(feature = "pathtrace")]
#[derive(Default)]
enum View {
    #[default]
    Empty,
    Geometry(neoblender_render::pathtracer::ProgressiveGeometry),
    Ready(neoblender_render::Progressive),
}

#[cfg(feature = "pathtrace")]
impl View {
    fn invalidate_lighting(&mut self) {
        *self = match std::mem::take(self) {
            Self::Ready(frame) => Self::Geometry(frame.into_geometry()),
            other => other,
        };
    }
}

#[cfg(feature = "pathtrace")]
impl Default for Tracer {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(feature = "pathtrace")]
impl Tracer {
    /// Register a borrowed RGB slice from Rust. WebAssembly can transfer its allocation directly.
    pub fn add_hdr(&mut self, path: &str, width: u32, height: u32, rgb: &[f32]) -> Result<(), JsError> {
        self.add_hdr_pixels(path, width, height, rgb.into())
    }
}

#[cfg(feature = "pathtrace")]
fn chunks3(v: &[f32]) -> Vec<[f64; 3]> {
    v.chunks_exact(3)
        .map(|c| [c[0] as f64, c[1] as f64, c[2] as f64])
        .collect()
}

#[cfg(feature = "pathtrace")]
#[wasm_bindgen]
impl Tracer {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Tracer {
        let mut scene = neoblender_ir::Scene::default();
        scene.environment.preset = neoblender_ir::EnvPreset::Solid;
        scene.environment.bg_color = [0.0; 3];
        Tracer {
            scene,
            assets: Default::default(),
            view: View::Empty,
            hidden_in_glossy: Vec::new(),
        }
    }

    /// Add one mesh part in world space: `positions`/`normals` xyz triples, `uvs`/`uv1` uv pairs (empty when
    /// absent), `indices` triangle corners, `material` an IR `Material` as JSON.
    #[wasm_bindgen(js_name = addMesh)]
    #[allow(clippy::too_many_arguments)]
    pub fn add_mesh(
        &mut self,
        id: &str,
        positions: &[f32],
        normals: &[f32],
        uvs: &[f32],
        uv1: &[f32],
        indices: &[u32],
        material: &str,
    ) -> Result<(), JsError> {
        let n = positions.len() / 3;
        if n == 0
            || positions.len() % 3 != 0
            || (!normals.is_empty() && normals.len() != positions.len())
            || (!uvs.is_empty() && uvs.len() != n * 2)
            || (!uv1.is_empty() && uv1.len() != n * 2)
            || indices.len() % 3 != 0
            || indices.iter().any(|&i| i as usize >= n)
        {
            return Err(JsError::new(&format!(
                "{id}: invalid mesh ({n} vertices, {} indices)",
                indices.len()
            )));
        }
        if ![positions, normals, uvs, uv1]
            .iter()
            .all(|values| values.iter().all(|x| x.is_finite()))
        {
            return Err(JsError::new(&format!("{id}: non-finite mesh data")));
        }
        let mat: neoblender_ir::Material =
            serde_json::from_str(material).map_err(|e| JsError::new(&format!("{id}: material: {e}")))?;
        let pairs = |v: &[f32]| -> Vec<[f64; 2]> {
            if v.len() == n * 2 {
                v.chunks_exact(2).map(|c| [c[0] as f64, c[1] as f64]).collect()
            } else {
                Vec::new()
            }
        };
        let mesh = neoblender_ir::TriMesh {
            positions: chunks3(positions),
            normals: if normals.len() == n * 3 {
                chunks3(normals)
            } else {
                Vec::new()
            },
            uvs: pairs(uvs),
            extra_uvs: pairs(uv1),
            indices: indices.chunks_exact(3).map(|t| [t[0], t[1], t[2]]).collect(),
            smooth_angle_deg: 180.0,
            source_normals: normals.len() == n * 3,
            ..Default::default()
        };
        self.scene.meshes.insert(id.to_string(), mesh);
        self.scene.materials.insert(id.to_string(), mat);
        self.scene.objects.insert(
            id.to_string(),
            neoblender_ir::SceneObject {
                id: id.to_string(),
                mesh_id: id.to_string(),
                material_id: id.to_string(),
                transform: neoblender_ir::Transform::IDENTITY,
                parent: None,
                rig_attach: None,
                visible: true,
                collection: "Viewer".to_string(),
                tags: Vec::new(),
            },
        );
        self.view = View::Empty;
        Ok(())
    }

    /// Register a decoded texture (RGBA8, rows top to bottom) under the path material image maps use.
    #[wasm_bindgen(js_name = addImage)]
    pub fn add_image(&mut self, path: &str, width: u32, height: u32, rgba: Vec<u8>) -> Result<(), JsError> {
        self.assets
            .add_image(path, width, height, rgba)
            .map_err(|e| JsError::new(&e))?;
        self.view.invalidate_lighting();
        Ok(())
    }

    /// Register a linear equirectangular world map (RGB floats, rows top to bottom) under `path`; name it
    /// as `environment.hdri_path` in `setWorld`.
    #[wasm_bindgen(js_name = addHdr)]
    pub fn add_hdr_pixels(&mut self, path: &str, width: u32, height: u32, rgb: Box<[f32]>) -> Result<(), JsError> {
        // The JavaScript glue has already copied the input into linear memory.
        // Both element types have the same alignment. A partial pixel fails
        // the checked cast before any existing registration is changed.
        let px: Box<[[f32; 3]]> = bytemuck::allocation::try_cast_slice_box(rgb)
            .map_err(|_| JsError::new("HDR pixels require complete RGB triples"))?;
        self.assets
            .add_hdr(path, width as usize, height as usize, px.into_vec())
            .map_err(|e| JsError::new(&e))?;
        self.view.invalidate_lighting();
        Ok(())
    }

    /// World and lights: JSON `{ "environment": Environment, "lights": [Light], "hidden_in_glossy": [id] }`
    /// (IR types; `hidden_in_glossy` names lights Blender keeps out of glossy rays).
    #[wasm_bindgen(js_name = setWorld)]
    pub fn set_world(&mut self, json: &str) -> Result<(), JsError> {
        let mut w: serde_json::Value = serde_json::from_str(json).map_err(|e| JsError::new(&format!("world: {e}")))?;
        if !w.is_object() {
            return Err(JsError::new("world must be a JSON object"));
        }
        let environment: neoblender_ir::Environment = serde_json::from_value(w["environment"].take())
            .map_err(|e| JsError::new(&format!("world.environment: {e}")))?;
        let lights: Vec<neoblender_ir::Light> = match w["lights"].take() {
            serde_json::Value::Null => Vec::new(),
            l => serde_json::from_value(l).map_err(|e| JsError::new(&format!("world.lights: {e}")))?,
        };
        self.hidden_in_glossy = match w["hidden_in_glossy"].take() {
            serde_json::Value::Null => Vec::new(),
            l => serde_json::from_value(l).map_err(|e| JsError::new(&format!("world.hidden_in_glossy: {e}")))?,
        };
        self.scene.environment = environment;
        self.scene.lights = lights;
        self.view.invalidate_lighting();
        Ok(())
    }

    /// Prepare after any asset or scene edit. Only mesh edits rebuild
    /// the geometry, traversal tree and contact tables. Returns the triangle count.
    pub fn prepare(&mut self, max_bounces: u32) -> u32 {
        let geometry = match std::mem::take(&mut self.view) {
            View::Ready(p) => p.into_geometry(),
            View::Geometry(g) => g,
            View::Empty => {
                let frame = neoblender_kernel::evaluate_frame(&self.scene, self.scene.timeline.start_frame as f64);
                neoblender_render::pathtracer::ProgressiveGeometry::new(&self.scene, &frame)
            }
        };
        let mut p = geometry.prepare(&self.scene, max_bounces, &mut self.assets);
        p.hide_in_glossy(&self.scene, &self.hidden_in_glossy);
        let n = p.triangles() as u32;
        self.view = View::Ready(p);
        n
    }

    /// Trace samples `sampleBase .. sampleBase + spp` for rows `y0 .. y1` of a `width` x `height` image.
    /// `camera` is 16 floats: eye xyz, forward xyz, right xyz, up xyz, tan(half fov x), tan(half fov y),
    /// lens radius, focus distance. Returns 9 floats per pixel (sums): radiance RGB, albedo RGB, normal.
    #[allow(clippy::too_many_arguments)]
    pub fn render(
        &mut self,
        camera: &[f32],
        width: u32,
        height: u32,
        y0: u32,
        y1: u32,
        spp: u32,
        seed: u32,
        sample_base: u32,
    ) -> Result<Vec<f32>, JsError> {
        if camera.len() < 16 || !camera[..16].iter().all(|x| x.is_finite()) {
            return Err(JsError::new("camera needs 16 finite floats"));
        }
        let rows = y1.min(height).saturating_sub(y0);
        if width == 0 || height == 0 || u64::from(rows) * u64::from(width) > (isize::MAX as u64 / 36) {
            return Err(JsError::new("invalid render dimensions"));
        }
        if sample_base.checked_add(spp).is_none() {
            return Err(JsError::new("sample range overflows u32"));
        }
        let View::Ready(p) = &mut self.view else {
            return Err(JsError::new("call prepare() first"));
        };
        let v = |i: usize| [camera[i], camera[i + 1], camera[i + 2]];
        let cam = neoblender_render::ProgressiveCamera {
            eye: v(0),
            fwd: v(3),
            right: v(6),
            up: v(9),
            half_w: camera[12],
            half_h: camera[13],
            aperture: camera[14],
            focus: camera[15],
        };
        Ok(p.render_rows(&cam, width, height, y0, y1, spp, seed, sample_base))
    }
}

/// Edge-aware A-Trous denoise of an averaged image with its albedo and normal guides (RGB float triples,
/// `width * height` each). Returns the denoised RGB.
#[cfg(feature = "pathtrace")]
pub fn denoise(color: &[f32], albedo: &[f32], normal: &[f32], width: u32, height: u32, passes: u32) -> Vec<f32> {
    let n = u64::from(width) * u64::from(height);
    if n > isize::MAX as u64 / 12 {
        return Vec::new();
    }
    let n = n as usize;
    let tri = |v: &[f32]| -> Vec<[f32; 3]> {
        let mut o: Vec<[f32; 3]> = v.chunks_exact(3).take(n).map(|c| [c[0], c[1], c[2]]).collect();
        o.resize(n, [0.0; 3]);
        o
    };
    let buffers = neoblender_render::DenoiseBuffers {
        width,
        height,
        color: tri(color),
        albedo: tri(albedo),
        normal: tri(normal),
        depth: Vec::new(),
    };
    neoblender_render::denoise_atrous(&buffers, passes as usize).into_flattened()
}

/// Denoise the three packed guide planes already copied into WebAssembly
/// by wasm-bindgen. Reuse those allocations and the filter's result.
#[cfg(feature = "pathtrace")]
#[wasm_bindgen(js_name = denoise)]
pub fn denoise_pixels(
    color: Box<[f32]>,
    albedo: Box<[f32]>,
    normal: Box<[f32]>,
    width: u32,
    height: u32,
    passes: u32,
) -> Result<Vec<f32>, JsError> {
    let count = u64::from(width) * u64::from(height);
    let plane = |v: Box<[f32]>| -> Result<Vec<[f32; 3]>, JsError> {
        if count == 0 || count.checked_mul(3) != Some(v.len() as u64) {
            return Err(JsError::new("expected one RGB triple per pixel for each denoise plane"));
        }
        let pixels: Box<[[f32; 3]]> =
            bytemuck::allocation::try_cast_slice_box(v).map_err(|_| JsError::new("incomplete RGB triple"))?;
        Ok(pixels.into_vec())
    };
    let buffers = neoblender_render::DenoiseBuffers {
        width,
        height,
        color: plane(color)?,
        albedo: plane(albedo)?,
        normal: plane(normal)?,
        depth: Vec::new(),
    };
    Ok(neoblender_render::denoise_atrous(&buffers, passes as usize).into_flattened())
}

/// Display complete row-band sums without sending three deinterleaved
/// float planes back and forth across the JavaScript boundary.
#[cfg(feature = "pathtrace")]
#[wasm_bindgen(js_name = resolveSums)]
pub fn resolve_sums(
    sums: Box<[f32]>,
    width: u32,
    height: u32,
    samples: u32,
    denoise: bool,
    look: &str,
    exposure: f32,
) -> Result<Vec<u8>, JsError> {
    use neoblender_render::PreviewFilter;
    let mode = if denoise {
        PreviewFilter::Atrous
    } else {
        PreviewFilter::Off
    };
    resolve_filtered(sums, width, height, samples, mode, look, exposure)
}

/// Sample-aware resolve of a complete film collected by workers.
#[cfg(feature = "pathtrace")]
#[wasm_bindgen(js_name = resolveGuidedSums)]
pub fn resolve_guided_sums(
    sums: Box<[f32]>,
    width: u32,
    height: u32,
    samples: u32,
    look: &str,
    exposure: f32,
) -> Result<Vec<u8>, JsError> {
    resolve_filtered(
        sums,
        width,
        height,
        samples,
        neoblender_render::PreviewFilter::Guided,
        look,
        exposure,
    )
}

#[cfg(feature = "pathtrace")]
fn resolve_filtered(
    sums: Box<[f32]>,
    width: u32,
    height: u32,
    samples: u32,
    mode: neoblender_render::PreviewFilter,
    look: &str,
    exposure: f32,
) -> Result<Vec<u8>, JsError> {
    use neoblender_render::{
        denoise_atrous, denoise_guided, tonemap::rgba8_encoder, DenoiseBuffers, PreviewFilter, ViewTransform,
    };
    let count = u64::from(width) * u64::from(height);
    if count == 0 || count.checked_mul(9) != Some(sums.len() as u64) {
        return Err(JsError::new("expected nine sums per pixel"));
    }
    if samples == 0 || !exposure.is_finite() {
        return Err(JsError::new("expected positive samples and finite exposure"));
    }
    let view = ViewTransform::from_str_loose(look).ok_or_else(|| JsError::new("unknown view transform"))?;
    let count = count as usize;
    let inv = 1.0 / samples as f32;
    let avg = |p: &[f32], i: usize| [p[i] * inv, p[i + 1] * inv, p[i + 2] * inv];
    let encode = rgba8_encoder(view, exposure);
    let mut out = Vec::with_capacity(count * 4);
    if mode == PreviewFilter::Off {
        for p in sums.chunks_exact(9) {
            out.extend_from_slice(&encode(avg(p, 0)));
        }
    } else {
        let mut guides = DenoiseBuffers {
            width,
            height,
            color: Vec::with_capacity(count),
            albedo: Vec::with_capacity(count),
            normal: Vec::with_capacity(count),
            depth: Vec::new(),
        };
        for p in sums.chunks_exact(9) {
            guides.color.push(avg(p, 0));
            guides.albedo.push(avg(p, 3));
            guides.normal.push(avg(p, 6));
        }
        drop(sums);
        let filtered = if mode == PreviewFilter::Guided {
            denoise_guided(&guides, samples)
        } else {
            denoise_atrous(&guides, 4)
        };
        for rgb in filtered {
            out.extend_from_slice(&encode(rgb));
        }
    }
    Ok(out)
}

#[cfg(all(test, feature = "pathtrace"))]
mod progressive_tests {
    use neoblender_ir::{ImageMap, Light, LightKind, Material, MaterialMaps, Scene, SceneObject, Transform, TriMesh};
    use neoblender_render::{Progressive, ProgressiveCamera};

    /// A 4 m floor under an area light, seen from above, with an in-memory texture on the floor.
    fn scene(textured: bool) -> Scene {
        let mut s = Scene::default();
        s.environment.preset = neoblender_ir::EnvPreset::Solid;
        s.environment.bg_color = [0.0; 3];
        let mut floor = TriMesh {
            positions: vec![[-2., -2., 0.], [2., -2., 0.], [2., 2., 0.], [-2., 2., 0.]],
            normals: vec![[0., 0., 1.]; 4],
            uvs: vec![[0., 0.], [1., 0.], [1., 1.], [0., 1.]],
            indices: vec![[0, 1, 2], [0, 2, 3]],
            smooth_angle_deg: 180.0,
            ..Default::default()
        };
        floor.source_normals = true;
        let mut m = Material::preset("floor");
        m.base_color = [1.0; 3];
        m.metallic = 0.0;
        m.roughness = 1.0;
        if textured {
            neoblender_render::register_image("mem:test-red", 2, 2, [255u8, 0, 0, 255].repeat(4)).unwrap();
            m.maps = Some(MaterialMaps {
                base_color: Some(ImageMap {
                    path: "mem:test-red".into(),
                    transform: [1., 0., 0., 0., 1., 0., 0., 0., 1.],
                    wrap_s: 1000,
                    wrap_t: 1000,
                    flip_y: false,
                    srgb: true,
                    channel: 0,
                    uv_set: 0,
                    nearest: false,
                }),
                ..Default::default()
            });
        }
        s.meshes.insert("floor".into(), floor);
        s.materials.insert("floor".into(), m);
        s.objects.insert(
            "floor".into(),
            SceneObject {
                id: "floor".into(),
                mesh_id: "floor".into(),
                material_id: "floor".into(),
                transform: Transform::IDENTITY,
                parent: None,
                rig_attach: None,
                visible: true,
                collection: "Scene".into(),
                tags: Vec::new(),
            },
        );
        s.lights.push(Light {
            id: "key".into(),
            kind: LightKind::Area {
                position: [0., 0., 2.],
                target: [0., 0., 0.],
                size: [1., 1.],
            },
            color: [1.0; 3],
            energy: 200.0,
        });
        s
    }

    fn top_view() -> ProgressiveCamera {
        ProgressiveCamera {
            eye: [0., 0., 6.],
            fwd: [0., 0., -1.],
            right: [1., 0., 0.],
            up: [0., 1., 0.],
            half_w: 0.3,
            half_h: 0.3,
            aperture: 0.0,
            focus: 1.0,
        }
    }

    fn mean(v: &[f32], offset: usize) -> [f32; 3] {
        let n = (v.len() / 9) as f32;
        std::array::from_fn(|c| v.chunks_exact(9).map(|p| p[offset + c]).sum::<f32>() / n)
    }

    #[test]
    fn tracer_keeps_geometry_through_lighting_edits_and_owns_its_images() {
        use super::{Tracer, View};
        let camera = [0., 0., 3., 0., 0., -1., 1., 0., 0., 0., 1., 0., 0.3, 0.3, 0., 1.];
        let render = |t: &mut Tracer| t.render(&camera, 6, 4, 0, 4, 2, 35, 0).unwrap();
        let world = |strength: f32| {
            serde_json::json!({"environment": {"preset": "solid", "hdri_path": "mem:world",
                "bg_color": [0.,0.,0.], "strength": strength}})
            .to_string()
        };
        let material = serde_json::to_string(&scene(true).materials["floor"]).unwrap();
        let floor = |t: &mut Tracer, s: f32| {
            t.add_mesh(
                "tile",
                &[-s, -s, 0., s, -s, 0., s, s, 0., -s, s, 0.],
                &[],
                &[0., 0., 1., 0., 1., 1., 0., 1.],
                &[],
                &[0, 1, 2, 0, 2, 3],
                &material,
            )
            .unwrap();
        };

        let (mut a, mut b) = (Tracer::new(), Tracer::new());
        a.add_hdr("mem:world", 1, 1, &[1., 0., 0.]).unwrap();
        b.add_hdr("mem:world", 1, 1, &[0., 1., 0.]).unwrap();
        for t in [&mut a, &mut b] {
            t.set_world(&world(1.)).unwrap();
            assert_eq!(t.prepare(2), 0);
        }
        assert_eq!(mean(&render(&mut a), 0), [2., 0., 0.]);
        assert_eq!(mean(&render(&mut b), 0), [0., 2., 0.]);

        // Both private registrations must override the red process-wide fallback.
        a.add_image("mem:test-red", 1, 1, vec![0, 0, 255, 255]).unwrap();
        b.add_image("mem:test-red", 1, 1, vec![0, 255, 0, 255]).unwrap();
        for t in [&mut a, &mut b] {
            floor(t, 2.);
            assert!(matches!(t.view, View::Empty));
            t.add_hdr("mem:world", 1, 1, &[1.; 3]).unwrap();
            assert_eq!(t.prepare(4), 2);
        }
        let blue = render(&mut a);
        let green = render(&mut b);
        assert!(mean(&blue, 3)[2] > 1.9);
        assert!(mean(&green, 3)[1] > 1.9);
        a.set_world(&world(0.25)).unwrap();
        assert!(matches!(a.view, View::Geometry(_)));
        a.add_image("mem:test-red", 1, 1, vec![0, 255, 0, 255]).unwrap();
        a.add_hdr("mem:world", 1, 1, &[4.; 3]).unwrap();
        assert!(matches!(a.view, View::Geometry(_)));
        assert_eq!(a.prepare(5), 2);
        let edited = render(&mut a);
        let mut fresh = Tracer::new();
        fresh.set_world(&world(0.25)).unwrap();
        fresh.add_image("mem:test-red", 1, 1, vec![0, 255, 0, 255]).unwrap();
        fresh.add_hdr("mem:world", 1, 1, &[4.; 3]).unwrap();
        floor(&mut fresh, 2.);
        fresh.prepare(5);
        assert_eq!(edited, render(&mut fresh));
        a.prepare(5);
        assert_eq!(edited, render(&mut a));
        floor(&mut a, 0.1);
        assert!(matches!(a.view, View::Empty));
        a.prepare(5);
        assert_ne!(edited, render(&mut a));
        assert_eq!(green, render(&mut b));
    }

    #[test]
    fn passes_refine_the_same_image_and_bands_tile_it() {
        let s = scene(false);
        let frame = neoblender_kernel::evaluate_frame(&s, 1.0);
        let mut p = Progressive::new(&s, &frame, 4);
        assert_eq!(p.triangles(), 2);
        let cam = top_view();
        let a = p.render_rows(&cam, 16, 16, 0, 16, 8, 7, 0);
        let b = p.render_rows(&cam, 16, 16, 0, 16, 8, 7, 8);
        assert_eq!(a.len(), 16 * 16 * 9);
        let (ma, mb) = (mean(&a, 0)[0] / 8.0, mean(&b, 0)[0] / 8.0);
        assert!(ma > 0.05, "lit floor: {ma}");
        assert!(a != b, "new sample indices give new samples");
        assert!((ma - mb).abs() < 0.25 * ma, "same image: {ma} vs {mb}");
        // Two bands are the full frame, sample for sample.
        let top = p.render_rows(&cam, 16, 16, 0, 8, 8, 7, 0);
        let bottom = p.render_rows(&cam, 16, 16, 8, 16, 8, 7, 0);
        assert_eq!([top, bottom].concat(), a);
    }

    #[test]
    fn a_light_hidden_from_glossy_rays_lights_but_leaves_no_highlight() {
        let render = |mirror: bool, hide: bool| {
            let mut s = scene(false);
            if mirror {
                let m = s.materials.get_mut("floor").unwrap();
                m.metallic = 1.0;
                m.roughness = 0.05;
            }
            let frame = neoblender_kernel::evaluate_frame(&s, 1.0);
            let mut p = Progressive::new(&s, &frame, 4);
            if hide {
                p.hide_in_glossy(&s, &["key".to_string()]);
            }
            mean(&p.render_rows(&top_view(), 16, 16, 0, 16, 32, 3, 0), 0)[0] / 32.0
        };
        // The mirror shows the light (it sits right above the floor), unless it is hidden from glossy rays.
        let (shown, hidden) = (render(true, false), render(true, true));
        assert!(
            shown > 0.5 && hidden < 0.01 * shown,
            "mirror: shown {shown}, hidden {hidden}"
        );
        // A diffuse floor is lit the same either way (next-event estimation alone carries it then).
        let (lit, lit_hidden) = (render(false, false), render(false, true));
        assert!((lit - lit_hidden).abs() < 0.1 * lit, "diffuse: {lit} vs {lit_hidden}");
    }

    #[test]
    fn registered_texture_colours_the_albedo_guide() {
        let s = scene(true);
        let frame = neoblender_kernel::evaluate_frame(&s, 1.0);
        let mut p = Progressive::new(&s, &frame, 4);
        let px = p.render_rows(&top_view(), 8, 8, 0, 8, 4, 1, 0);
        let alb = mean(&px, 3);
        assert!(alb[0] > 3.0 && alb[1] < 0.1 && alb[2] < 0.1, "red albedo: {alb:?}");
    }
}

#[cfg(all(test, feature = "pathtrace"))]
mod progressive_timing {
    /// NB_TIME_GLB=scene.raw.glb cargo test --release -p neoblender-wasm progressive_timing -- --ignored --nocapture
    #[test]
    #[ignore]
    fn prepare_time_of_a_real_scene() {
        let Ok(path) = std::env::var("NB_TIME_GLB") else { return };
        let asset = neoblender_export::gltf_import::import_gltf_asset(std::path::Path::new(&path)).unwrap();
        let mut scene = neoblender_ir::Scene::default();
        for (i, p) in asset.parts.iter().enumerate() {
            let id = format!("p{i}");
            scene.meshes.insert(id.clone(), p.mesh.clone());
            let m = p
                .material
                .map(|k| asset.materials[k].clone())
                .unwrap_or_else(|| neoblender_ir::Material::preset("x"));
            scene.materials.insert(id.clone(), m);
            scene.objects.insert(
                id.clone(),
                neoblender_ir::SceneObject {
                    id: id.clone(),
                    mesh_id: id.clone(),
                    material_id: id,
                    transform: neoblender_ir::Transform::IDENTITY,
                    parent: None,
                    rig_attach: None,
                    visible: true,
                    collection: "x".into(),
                    tags: vec![],
                },
            );
        }
        let t = std::time::Instant::now();
        let frame = neoblender_kernel::evaluate_frame(&scene, 1.0);
        eprintln!("evaluate_frame {:?}", t.elapsed());
        let t = std::time::Instant::now();
        let p = neoblender_render::Progressive::new(&scene, &frame, 6);
        eprintln!("Progressive::new {:?} tris {}", t.elapsed(), p.triangles());
    }
}
