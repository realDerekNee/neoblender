//! WebAssembly bindings for NeoBlender: the `.nb` DSL (legacy `.hb` accepted), lint, `.glb` export, studio previews (quad /
//! single views / 3x3 filmstrip), SVG blueprints and, with the `pathtrace` feature, the CPU path tracer.
//!
//! Everything here calls the same crate functions with the same arguments as `neoblender eval` (crates/neoblender-cli),
//! so outputs are byte-identical to the native CLI. Not available on wasm: OIDN (dlopen), ffmpeg video
//! (subprocess), the Blender bridge (Unix socket + subprocess) and file import/export (no filesystem).
//!
//! The `core` module is plain Rust (`Result<_, String>`) so it can be tested natively; the
//! `#[wasm_bindgen]` layer below only converts errors and names.

use wasm_bindgen::prelude::*;

pub mod core {
    use neoblender_dsl::SceneSession;
    use neoblender_ir::{EvaluatedFrame, Scene, SceneSummary};
    use neoblender_kernel::evaluate_frame;
    use neoblender_render::{render_blueprint_svg, render_filmstrip, render_studio, StudioOptions, StudioView};
    use serde_json::json;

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

    /// Same as `neoblender-cli`'s `mcp::sample_timeline_frames` (kept in sync by the byte-identity test).
    pub fn sample_timeline_frames(scene: &Scene, count_override: Option<usize>) -> Vec<EvaluatedFrame> {
        let s = scene.timeline.start_frame as f64;
        let e = scene.timeline.end_frame as f64;
        if e <= s {
            let n = count_override.unwrap_or(1);
            let f = evaluate_frame(scene, s);
            return vec![f; n.max(1)];
        }
        match count_override {
            Some(n) => {
                let n = n.max(1);
                (0..n)
                    .map(|i| {
                        let u = if n == 1 { 0.0 } else { i as f64 / (n - 1) as f64 };
                        evaluate_frame(scene, s + (e - s) * u)
                    })
                    .collect()
            }
            None => (scene.timeline.start_frame..=scene.timeline.end_frame)
                .map(|f| evaluate_frame(scene, f as f64))
                .collect(),
        }
    }

    pub struct Core {
        pub session: SceneSession,
        pub summary: SceneSummary,
    }

    impl Default for Core {
        fn default() -> Self {
            Self::new()
        }
    }

    impl Core {
        pub fn new() -> Self {
            let session = SceneSession::new();
            let summary = SceneSummary::from_scene(&session.scene);
            Self { session, summary }
        }

        /// Evaluate a script (`reset = true` is what `neoblender eval` does). Returns
        /// `{"summary", "delta", "text", "delta_text"}` as JSON; `text` is what the CLI prints. A script with
        /// `expect(...)` lines adds `"expect"` (the report) and `"expect_text"` (the CLI's EXPECT lines).
        pub fn eval(&mut self, src: &str, reset: bool) -> Result<String, String> {
            let (summary, diff) = self.session.eval_script(src, reset)?;
            let mut out = json!({
                "summary": summary,
                "delta": diff,
                "text": summary.to_compact_text(),
                "delta_text": diff.to_compact_text(&summary),
            });
            if let Some(rep) = self.session.verify_expectations(None) {
                out["expect_text"] = json!(rep.to_compact_text());
                out["expect"] = json!(rep);
            }
            self.summary = summary;
            Ok(out.to_string())
        }

        fn frame_or_start(&self, frame: Option<f64>) -> f64 {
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
            // Framing for a width x height picture; without one, the CLI's default 800 x 600 (as `cli_text`).
            let (w, h) = (width.unwrap_or(800).max(1), height.unwrap_or(600).max(1));
            let lint = self.session.lint(true, w as f64 / h as f64);
            let text = lint.to_compact_text();
            let cli_text = if text.is_empty() {
                "LINT: CLEAN".to_string()
            } else {
                format!("LINT:\n{}", text)
            };
            json!({ "clean": text.is_empty(), "text": text, "cli_text": cli_text, "report": lint }).to_string()
        }

        pub fn glb(&self) -> Result<Vec<u8>, String> {
            neoblender_export::export_glb_bytes(&self.session.scene)
        }

        /// `neoblender eval --render out.png --view <view> -W <width> -H <height> [--frame f]`.
        pub fn render_studio_png(&self, width: u32, height: u32, view: &str, frame: Option<f64>) -> Vec<u8> {
            let scene = &self.session.scene;
            let ev = evaluate_frame(scene, self.frame_or_start(frame));
            let opts = StudioOptions {
                width,
                height,
                view: parse_view(view),
                ..StudioOptions::default()
            };
            render_studio(scene, &ev, &opts).encode_png()
        }

        /// `neoblender eval --filmstrip out.png -W <width> -H <height>`: 3x3 cells of (width/3, height/3), min 200x150.
        pub fn render_filmstrip_png(&self, width: u32, height: u32) -> Vec<u8> {
            let scene = &self.session.scene;
            let frames = sample_timeline_frames(scene, Some(9));
            render_filmstrip(scene, &frames, 3, 3, (width / 3).max(200), (height / 3).max(150), true).encode_png()
        }

        /// `neoblender eval --draw out.svg [--frame f]` (fixed 1200x900 sheet, like the CLI).
        pub fn blueprint_svg(&self, frame: Option<f64>) -> String {
            let scene = &self.session.scene;
            let ev = evaluate_frame(scene, self.frame_or_start(frame));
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
            use neoblender_render::{render_pathtrace_with_stats, PathTraceOptions, ViewTransform};
            let view = ViewTransform::from_str_loose(look)
                .ok_or_else(|| format!("unknown view transform '{}' (agx|standard)", look))?;
            let scene = &self.session.scene;
            let ev = evaluate_frame(scene, self.frame_or_start(frame));
            let opts = PathTraceOptions {
                width,
                height,
                samples,
                denoise,
                view,
                exposure,
                ..PathTraceOptions::default()
            };
            let (img, st) = render_pathtrace_with_stats(scene, &ev, &opts);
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
    let mut f = vec!["eval", "lint", "glb", "studio", "filmstrip", "svg"];
    if cfg!(feature = "pathtrace") {
        f.push("pathtrace");
    }
    serde_json::to_string(&f).unwrap_or_default()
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

    /// Evaluate DSL. Returns JSON `{summary, delta, text, delta_text}`; throws with the CLI's error text.
    pub fn eval(&mut self, src: &str, reset: bool) -> Result<String, JsError> {
        self.core.eval(src, reset).map_err(|e| JsError::new(&e))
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
    pub fn lint_json(&self, width: Option<u32>, height: Option<u32>) -> String {
        self.core.lint_json(width, height)
    }

    /// Binary glTF of the scene (byte-identical to `neoblender eval --out x.glb`).
    pub fn glb(&self) -> Result<Vec<u8>, JsError> {
        self.core.glb().map_err(|e| JsError::new(&e))
    }

    /// Studio preview PNG. `view`: quad | iso | cam | front | right | left | back | top.
    #[wasm_bindgen(js_name = renderStudio)]
    pub fn render_studio(&self, width: u32, height: u32, view: &str, frame: Option<f64>) -> Vec<u8> {
        self.core.render_studio_png(width, height, view, frame)
    }

    /// 3x3 animation filmstrip PNG (`width`/`height` as passed to the CLI's -W/-H).
    #[wasm_bindgen(js_name = renderFilmstrip)]
    pub fn render_filmstrip(&self, width: u32, height: u32) -> Vec<u8> {
        self.core.render_filmstrip_png(width, height)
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
        let (png, trace_ms, denoise_ms, denoiser) = self
            .core
            .render_pathtrace_png(width, height, samples, frame, denoise, look, exposure)
            .map_err(|e| JsError::new(&e))?;
        PT_STATS.with(|s| {
            *s.borrow_mut() = serde_json::json!({
                "trace_ms": trace_ms, "denoise_ms": denoise_ms, "denoiser": denoiser
            })
            .to_string()
        });
        Ok(png)
    }

    pub fn snapshot(&mut self, name: &str) {
        self.core.session.snapshot(name);
    }

    pub fn rollback(&mut self, name: &str) -> Result<(), JsError> {
        self.core.session.rollback(name).map_err(|e| JsError::new(&e))?;
        self.core.summary = neoblender_ir::SceneSummary::from_scene(&self.core.session.scene);
        Ok(())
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
