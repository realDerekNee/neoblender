//! Unified NeoBlender CLI, MCP stdio server, and HTTP worker (`hb`).
//!
//! Subcommands:
//! - `neoblender eval <script.nb> ...`: evaluate a DSL script and export meshes, renders, `.blend`, or MP4.
//! - `neoblender inspect <file.blend>`: summarize an existing `.blend` file into compact semantic JSON.
//! - `neoblender check <scene> [--profile general|game|print] [--device web|mobile|pc]`: export checks (topology,
//!   orientation, UVs, print size) and device budgets.
//! - `neoblender measure <scene> --between a b | --ray o d | --bounds a`: exact distance, overlap, ray cast, bounds.
//! - `neoblender compare <scene> --ref picture.png`: how the silhouette at one view matches a reference picture.
//! - `neoblender fetch <https-url> --kind ...`: the safe download step (see [`fetch`]).
//! - `neoblender mcp`: start the 5-tool Model Context Protocol stdio server.
//! - `neoblender serve [--port 8765]`: start the persistent HTTP worker.
//! - `neoblender blender <status|shutdown>`: manage the persistent headless Blender bridge daemon.
//! - `neoblender daemon <start|stop|status>`: keep a warm render process that `eval` / `render` reuse.

mod agx;
mod bpy;
mod check;
mod compare;
mod daemon;
mod destinations;
mod device;
pub mod fetch;
mod http;
mod live;
mod mcp;
#[cfg(feature = "portable-math")]
mod portable_math;
mod readback;
mod relight;
mod requests;
mod studio_shots;
mod three;

use neoblender_bridge::{BlenderBridge, BlenderEngine};
use neoblender_dsl::SceneSession;
use neoblender_export::export_with_aspect;
use neoblender_kernel::evaluate_frame;
use neoblender_render::{
    prepare_scene_for_blender, render_blueprint_svg, render_studio_sampled, render_timeline_filmstrip, AnimRenderStats,
    PathTraceOptions, StudioOptions, StudioSamples, StudioView, VideoMode, VideoOptions, ViewTransform,
};
use std::io::Read;
use std::path::Path;
use std::time::Instant;

const SKILL_DOC: &str = include_str!("../../../SKILL.md");

// A single stdout document for automation. Keep user-facing diagnostics on
// stderr and preserve completed artifacts even when a later stage fails.
thread_local! {
    static JSON_REPORT: std::cell::RefCell<Option<serde_json::Value>> = const { std::cell::RefCell::new(None) };
}
pub(crate) fn json_mode() -> bool {
    JSON_REPORT.with(|r| r.borrow().is_some())
}
pub(crate) fn report_field(key: &str, value: serde_json::Value) {
    JSON_REPORT.with(|r| {
        if let Some(report) = r.borrow_mut().as_mut() {
            report[key] = value;
        }
    });
}
pub(crate) fn artifact(path: &Path, kind: &str, details: serde_json::Value) {
    if !json_mode() {
        return;
    }
    if let Ok(meta) = std::fs::metadata(path) {
        let canonical = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        JSON_REPORT.with(|r| {
            if let Some(report) = r.borrow_mut().as_mut() {
                report["artifacts"].as_array_mut().unwrap().push(serde_json::json!({
                    "path": canonical, "kind": kind, "bytes": meta.len(), "details": details
                }));
            }
        });
    }
}
/// Include the sampling budget and actual display profile on traced artifacts.
fn traced_artifact(
    path: &Path,
    kind: &str,
    mut details: serde_json::Value,
    glass_samples: u32,
    seed: Option<u32>,
    view: Option<ViewTransform>,
) {
    if !json_mode() {
        return;
    }
    if glass_samples > 0 {
        details["requested_glass_spp"] = serde_json::json!(glass_samples);
    }
    if let Some(seed) = seed {
        details["seed"] = serde_json::json!(seed);
    }
    if let Some(view) = view {
        details["look"] = serde_json::json!(view.name());
        if let Some(profile) = neoblender_render::tonemap::agx_profile(view) {
            details["agx_profile"] = serde_json::json!(profile);
        }
    }
    artifact(path, kind, details);
}
/// Adds `key` to the artifact entry already reported for `path`.
pub(crate) fn artifact_field(path: &Path, key: &str, value: serde_json::Value) {
    if !json_mode() {
        return;
    }
    let canonical = serde_json::json!(std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf()));
    JSON_REPORT.with(|r| {
        if let Some(report) = r.borrow_mut().as_mut() {
            if let Some(a) = report["artifacts"]
                .as_array_mut()
                .and_then(|xs| xs.iter_mut().rev().find(|a| a["path"] == canonical))
            {
                a[key] = value;
            }
        }
    });
}
/// Structured fields of a Blender startup crash (see `neoblender_bridge::startup_crash_message`):
/// `{"kind": "blender_startup_crash", "signal", "signal_name", "mode", "runtime", "log", "crash_report"}`.
fn startup_crash_details(e: &str) -> Option<serde_json::Value> {
    let start = e.find("Blender crashed during startup (signal ")?;
    let rest = &e[start + "Blender crashed during startup (signal ".len()..];
    let (sig, rest) = rest.split_once(", ")?;
    let (name, rest) = rest.split_once(") in ")?;
    let mode = rest.split_once(" mode")?.0;
    let field = |label: &str| {
        e[start..]
            .lines()
            .find_map(|l| l.strip_prefix(label))
            .map(|v| v.trim().to_string())
    };
    Some(serde_json::json!({
        "kind": "blender_startup_crash",
        "signal": sig.trim().parse::<i32>().ok(),
        "signal_name": name,
        "mode": mode,
        "runtime": field("Runtime: "),
        "log": field("Log: "),
        "crash_report": field("Blender crash report: "),
        "cause": field("Cause: ").map(|c| if c.contains("Metal GPU probe") { "metal_gpu_probe".to_string() } else { c }),
        "sandbox": field("Sandbox: ").and_then(|s| s.split_whitespace().next().map(str::to_string)),
    }))
}
fn error_info(e: &str) -> (&'static str, &'static str) {
    if e.starts_with("EXPECT:") || e.starts_with("EXPECT FAIL[") {
        (
            "EXPECT",
            "Declare expect(...) checks and fix failing measurements before exporting. No outputs were written.",
        )
    } else if e.starts_with("path conflict:") {
        (
            "OUTPUT_CONFLICT",
            "Choose separate paths for the input and each output, including companion files and links.",
        )
    } else if e.starts_with("invalid value for --agx-lut") {
        (
            "ARGUMENT",
            "Provide a readable AgX Base sRGB .cube with finite RGB triples on the unit domain, up to 64 MiB.",
        )
    } else if e.starts_with("DSL: ") {
        ("DSL", "Check the DSL function names and syntax in README.md and SKILL.md, or run neoblender skill; use neoblender eval --lint after correcting the script.")
    } else if e.starts_with(fetch::REFUSED_PREFIX) {
        ("FETCH", "Nothing was saved; error.details.refusal says why. scheme/url/userinfo: give a plain https:// URL. address_private: only public internet hosts. wrong_type/executable: the URL did not return the declared --kind (often a sign-in or error page). too_large: --max-mb (at most 512) or a smaller file. offline/tls/timeout/http_*: network or server side. no_curl: install curl 7.63+.")
    } else if e.contains("native bpy unsupported") && e.contains("factory objects retained") {
        ("BPY_FACTORY_OBJECTS", "For a new authored script, add bpy.ops.wm.read_factory_settings(use_empty=True) before creating objects; for an existing project, remove --native-only to preserve its contents and use Blender.")
    } else if e.contains("native bpy unsupported") {
        (
            "BPY_UNSUPPORTED",
            "Remove --native-only to use real Blender fallback, or replace the unsupported bpy operation.",
        )
    } else if e.contains("Blender crashed during startup") && e.contains("Metal GPU probe") {
        ("BLENDER_RUNTIME", "Blender crashed in its Metal GPU probe because this environment blocks GPU access (an Agent sandbox such as Codex's); Blender 5.2.x does this, and NeoBlender did not start it again. Run the command outside the sandbox (in Codex, rerun it with escalated permissions), or set NEOBLENDER_BLENDER to Blender 5.3 or newer, which starts inside the sandbox and uses the CPU. Commands that do not need Blender (eval, render, --out .glb/.usda/.obj) keep working.")
    } else if e.contains("Blender crashed during startup") {
        ("BLENDER_RUNTIME", "Blender itself crashed while starting (signal and logs in the message, see error.details), before NeoBlender could connect; NeoBlender did not start it again. This is not a socket or scene problem: run the command where Blender can start normally (outside the Agent sandbox, or where the sandbox allows GPU/Metal access), or set NEOBLENDER_BLENDER to another Blender build. Commands that do not need Blender (eval, render, --out .glb/.usda/.obj) keep working.")
    } else if e.contains("Blender daemon") || e.contains("Blender socket") || e.contains("locate headless bpy") {
        ("BLENDER_RUNTIME", "Run neoblender blender ping; select a working Blender with NEOBLENDER_BLENDER or bpy Python with NEOBLENDER_BPY_PYTHON. Check the daemon log. Blender needs permission to start a subprocess and use a local Unix socket.")
    } else if e.contains("three.js helper") || e.contains("Node") || e.contains("three.js runtime") {
        ("THREE_RUNTIME", "Run npm ci in interop/three; set NEOBLENDER_THREE_HOME if the helper is elsewhere and NEOBLENDER_CHROME for Chrome. Local pages require permission to bind a loopback port and launch Chrome.")
    } else if e.starts_with("reference: ") {
        (
            "REFERENCE",
            "Give a PNG or JPEG of the subject as a cut-out (transparent background) or on a plain background, cropped to it.",
        )
    } else if e.starts_with("measure: no object") {
        (
            "OBJECT",
            "Use an object id of the scene: neoblender eval <scene> --json lists them under summary.objects.",
        )
    } else if e.contains("No such file or directory") {
        ("INPUT_OR_OUTPUT_PATH", "Check the exact path in the message, current working directory and prior command status. Create the output parent directory if missing; do not run a dependent command until its input exists.")
    } else if e.contains("unknown")
        || e.contains("requires")
        || e.contains("missing argument")
        || e.contains("expects")
        || e.contains("usage:")
        || e.contains("invalid value")
    {
        (
            "ARGUMENT",
            "Run neoblender --help for the accepted options; provide values for all output and numeric flags.",
        )
    } else {
        ("EXECUTION", "Confirm input paths, output directories and supported DSL syntax with neoblender --help and neoblender skill; retry the failing stage separately.")
    }
}
// Movies own their prepared context. A second traced output can also
// reuse the layout after the movie releases that context. Keep the
// normal cache policy in persistent commands and the daemon worker.
fn single_output(args: &[String]) -> bool {
    if !matches!(args.get(1).map(String::as_str), Some("eval" | "render" | "bpy")) {
        return false;
    }
    let mut captures = 0;
    let mut still = false;
    for arg in &args[2..] {
        match arg.as_str() {
            "--shots" => return false,
            "--mp4" | "--lights" => captures += 1,
            // A LightMix capture can also deliver its own path-traced PNG.
            "--pathtrace" | "--pt" | "--lightmix" => still = true,
            _ => {}
        }
    }
    captures + usize::from(still) <= 1
}

/// CLI entry point shared by the `neoblender` binary and the legacy `hb` alias.
pub fn main() {
    #[cfg(feature = "portable-math")]
    neoblender_render::use_portable_math_cache();
    let args: Vec<String> = std::env::args().collect();
    // A warm `neoblender daemon` of this very build runs the command instead (same code, same output);
    // anything that keeps it from doing so falls through to the in-process path.
    if let Some(code) = daemon::forward(&args) {
        std::process::exit(code);
    }
    let code = if single_output(&args) {
        neoblender_render::bvh::with_single_output(|| run_main(args))
    } else {
        run_main(args)
    };
    if code != 0 {
        std::process::exit(code);
    }
}

/// One CLI invocation (argv including the program name); returns the process exit status. The binary and the
/// daemon worker both run commands through here, so their stdout/stderr and status are the same.
pub(crate) fn run_main(mut args: Vec<String>) -> i32 {
    JSON_REPORT.with(|r| *r.borrow_mut() = None);
    let command = args.get(1).cloned().unwrap_or_default();
    let wants_json = matches!(
        command.as_str(),
        "eval"
            | "render"
            | "relight"
            | "bpy"
            | "three"
            | "inspect"
            | "blender"
            | "daemon"
            | "doctor"
            | "check"
            | "measure"
            | "compare"
            | "fetch"
    ) && args.iter().any(|a| a == "--json");
    if wants_json {
        args.retain(|a| a != "--json");
        JSON_REPORT.with(|r| {
            *r.borrow_mut() = Some(serde_json::json!({
                "schema": "neoblender-cli-v1", "command": command, "ok": false, "artifacts": []
            }))
        });
    }
    let started = Instant::now();
    let result = run(&args);
    if wants_json {
        let mut report = JSON_REPORT.with(|r| r.borrow_mut().take().unwrap());
        report["ok"] = serde_json::json!(result.is_ok());
        report["wall_ms"] = serde_json::json!(started.elapsed().as_secs_f64() * 1000.0);
        if let Err(ref e) = result {
            let (code, hint) = error_info(e);
            report["error"] = serde_json::json!({"code": code, "message": e, "hint": hint});
            if let Some(details) = startup_crash_details(e).or_else(|| fetch::refusal_details(e)) {
                report["error"]["details"] = details;
            }
        }
        println!("{}", report);
    } else if let Err(ref e) = result {
        eprintln!("error: {}\nHint: {}", e, error_info(e).1);
    }
    i32::from(result.is_err())
}

fn run(args: &[String]) -> Result<(), String> {
    if args.len() < 2 {
        print_usage();
        return Ok(());
    }

    if matches!(
        args[1].as_str(),
        "eval"
            | "render"
            | "relight"
            | "bpy"
            | "three"
            | "inspect"
            | "blender"
            | "daemon"
            | "check"
            | "measure"
            | "compare"
            | "fetch"
    ) && args[2..].iter().any(|a| a == "--help" || a == "-h")
    {
        print_usage();
        return Ok(());
    }
    if matches!(args[1].as_str(), "bpy" | "three" | "render") && args[2..].iter().any(|v| v == "--require-expect") {
        return Err("--require-expect is only available for DSL scripts with eval".into());
    }
    match args[1].as_str() {
        "eval" => cmd_eval_scene(&args[2..], None, None),
        "bpy" => bpy::run(&args[2..]),
        "three" => three::run(&args[2..]),
        "render" => {
            let path = args
                .get(2)
                .ok_or("usage: neoblender render scene.json [eval options]")?;
            let input = std::fs::read(path).map_err(|e| e.to_string())?;
            three::render(input, path, &args[3..])
        }
        "relight" => relight::run(&args[2..]),
        "inspect" => cmd_inspect(&args[2..]),
        "check" => check::cmd_check(&args[2..]),
        "measure" => check::cmd_measure(&args[2..]),
        "compare" => compare::cmd_compare(&args[2..]),
        "fetch" => fetch::cmd_fetch(&args[2..]),
        "mcp" => {
            neoblender_render::prepare_persistent();
            mcp::run_mcp_stdio()
        }
        "serve" => {
            let mut port = 8765u16;
            let mut i = 2;
            while i < args.len() {
                if args[i] == "--port" && i + 1 < args.len() {
                    port = args[i + 1].parse().unwrap_or(8765);
                    i += 2;
                } else {
                    i += 1;
                }
            }
            neoblender_render::prepare_persistent();
            http::run_http_server(port)
        }
        "blender" => cmd_blender(&args[2..]),
        "daemon" => daemon::command(&args[2..]),
        "doctor" => cmd_doctor(&args[2..]),
        "skill" => {
            print!("{}", SKILL_DOC);
            Ok(())
        }
        "--version" | "-V" | "version" => {
            println!("neoblender (hb) {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        "--help" | "-h" | "help" => {
            print_usage();
            Ok(())
        }
        other => Err(format!("unknown subcommand '{}' (run `hb --help`)", other)),
    }
}

const VALUE_FLAGS: &[&str] = &[
    "--out",
    "-o",
    "--render",
    "--studio",
    "--studio-samples",
    "--bake-materials",
    "--view",
    "--filmstrip",
    "--pathtrace",
    "--pt",
    "--blend",
    "--cycles",
    "--eevee",
    "--draw",
    "--svg",
    "--mp4",
    "--mp4-range",
    "--shutter",
    "--motion-steps",
    "--width",
    "-W",
    "--height",
    "-H",
    "--samples",
    "--glass-samples",
    "--contact-shadow",
    "--seed",
    "-s",
    "--frame",
    "-f",
    "--look",
    "--agx-lut",
    "--view-transform",
    "--exposure",
    "--device",
    "--glb-camera-specs",
    "--region",
    "--over",
    "--quality",
    "--shots",
    "--presets",
    "--lights",
    "--lightmix",
    "--exr-compression",
    "--light-groups",
];
fn parse_value<T: std::str::FromStr>(flag: &str, value: &str) -> Result<T, String> {
    value.parse().map_err(|_| format!("invalid value '{value}' for {flag}"))
}
fn eval_argument_error(flag: &str) -> String {
    fn distance(a: &str, b: &str) -> usize {
        let mut row: Vec<_> = (0..=b.len()).collect();
        for (i, x) in a.bytes().enumerate() {
            let mut diag = row[0];
            row[0] = i + 1;
            for (j, y) in b.bytes().enumerate() {
                let old = row[j + 1];
                row[j + 1] = (diag + usize::from(x != y)).min(old + 1).min(row[j] + 1);
                diag = old;
            }
        }
        row[b.len()]
    }
    match VALUE_FLAGS
        .iter()
        .chain(
            [
                "--lint",
                "--no-denoise",
                "--transparent",
                "--mp4-pathtrace",
                "--no-temporal",
                "--temporal-filter",
                "--temporal-filter=centered",
                "--revert",
            ]
            .iter(),
        )
        .min_by_key(|f| distance(flag, f))
    {
        Some(s) if distance(flag, s) <= 2 => format!("unknown eval option '{flag}'; did you mean {s}?"),
        _ => format!("unknown eval option or extra input '{flag}' (run neoblender eval --help)"),
    }
}

/// Use one native export policy for CLI and MCP. Keep the prepared scene for read-back,
/// without replacing the live session's IK targets with sampled rotations.
fn export_native<'a>(
    scene: &'a neoblender_ir::Scene,
    path: &Path,
    pose: Option<&neoblender_ir::EvaluatedFrame>,
    bake_materials: Option<u32>,
    aspect: f64,
) -> Result<(String, std::borrow::Cow<'a, neoblender_ir::Scene>), String> {
    let prepared = if readback::Format::of(path) == Some(readback::Format::Glb) {
        let ready = neoblender_kernel::try_scene_for_glb(scene)?;
        match bake_materials {
            Some(n) => neoblender_render::bake::materials(ready, n)?,
            None => ready,
        }
    } else {
        std::borrow::Cow::Borrowed(scene)
    };
    Ok((export_with_aspect(&prepared, path, pose, aspect)?, prepared))
}

fn blend_details(st: &neoblender_bridge::CompileStats) -> serde_json::Value {
    serde_json::json!({"objects":st.objects,"materials":st.materials,"rigs":st.rigs,"actions":st.actions,
        "ms":st.compile_ms, "editable_booleans":st.editable_booleans,"boolean_fallbacks":st.boolean_fallbacks})
}

// Resolve offsets before sampling any poses. Keep the scene's timeline
// intact, including the original origin and key interpolation.
fn movie_window(
    timeline: &neoblender_ir::Timeline,
    window: Option<&str>,
) -> Result<std::ops::RangeInclusive<u32>, String> {
    let start = timeline.start_frame;
    let end = timeline.end_frame.max(start);
    let Some(spec) = window else { return Ok(start..=end) };
    let invalid = || {
        format!(
            "NB_MP4_FRAME_RANGE expects inclusive zero-based START:END within {} frames",
            u64::from(end - start) + 1
        )
    };
    let (first, last) = spec.split_once(':').ok_or_else(invalid)?;
    let first: u32 = first.parse().map_err(|_| invalid())?;
    let last: u32 = last.parse().map_err(|_| invalid())?;
    if first > last || last > end - start {
        return Err(invalid());
    }
    Ok(start + first..=start + last)
}

fn movie_interval(
    timeline: &neoblender_ir::Timeline,
    spec: &str,
) -> Result<neoblender_render::video::VideoRange, String> {
    let invalid = || {
        format!(
            "--mp4-range expects inclusive START:END within {}:{}",
            timeline.start_frame,
            timeline.end_frame.max(timeline.start_frame)
        )
    };
    let (first, last) = spec.split_once(':').ok_or_else(invalid)?;
    let frame = |s: &str| s.parse::<u32>().map_err(|_| invalid());
    neoblender_render::video::VideoRange::on_timeline(timeline, frame(first)?..=frame(last)?).map_err(|_| invalid())
}

// Validate both CLI and environment windows before any companion artifact
// is written. The explicit absolute range takes priority over legacy offsets.
fn movie_plan(
    timeline: &neoblender_ir::Timeline,
    args: &[String],
) -> Result<Option<neoblender_render::video::VideoRange>, String> {
    let mut explicit = None;
    let mut output = false;
    let mut flags = args.iter().map(String::as_str);
    while let Some(flag) = flags.next() {
        if !VALUE_FLAGS.contains(&flag) {
            continue;
        }
        let value = flags.next();
        match flag {
            "--mp4-range" => explicit = Some(value.ok_or("--mp4-range requires a value")?),
            "--mp4" => output = true,
            _ => {}
        }
    }
    if let Some(spec) = explicit {
        if !output {
            return Err("--mp4-range requires --mp4".into());
        }
        return movie_interval(timeline, spec).map(Some);
    }
    if !output {
        return Ok(None);
    }
    let range = movie_window(timeline, neoblender_ir::envvar::var("MP4_FRAME_RANGE").ok().as_deref())?;
    Ok(Some(range.into()))
}

fn movie_sampling(samples: Option<u32>) -> Result<(u32, neoblender_render::video::VideoSampling), String> {
    use neoblender_render::video::VideoSampling;
    match samples {
        Some(0) => Err("Path-traced video requires at least one sample per pixel".into()),
        Some(n) => Ok((n, VideoSampling::Full)),
        None => Ok((neoblender_render::PREVIEW_SPP, VideoSampling::Preview)),
    }
}

fn video_details(st: &AnimRenderStats, width: u32, height: u32, mode: VideoMode, wall_ms: f64) -> serde_json::Value {
    let spp = match mode {
        VideoMode::Studio => None,
        VideoMode::PathTrace { samples, .. } => Some(samples),
    };
    // Only incremental GPU sessions return command timestamps. Zero on
    // an unprofiled backend would incorrectly suggest the work was free.
    let metal = st.gpu_pipeline_slots > 0;
    // A request is not a measurement. Mixed, cached and adaptive movies
    // have no uniform per-frame fresh sample count.
    let uniform_spp = spp.filter(|_| {
        metal
            && st.frames_rendered > 0
            && st.full_spp_frames == st.frames_rendered
            && st.sample_reuse_frames == 0
            && st.static_reuse_frames == 0
            && st.single_frame_gpu_frames == 0
            && st.cpu_frames == 0
    });
    let timing = serde_json::json!({
        "wall_ms": wall_ms,
        "stages_may_overlap": true,
        "geometry_update_ms": st.geometry_update_ms(),
        "slot_wait_ms": metal.then_some(st.slot_wait_ms),
        "deferred_wait_ms": metal.then_some(st.deferred_wait_ms),
        "trace_call_ms": st.trace_ms,
        "trace_gpu_ms": st.used_gpu.then_some(st.trace_gpu_ms),
        "denoise_post_gpu_ms": st.used_gpu.then_some(st.denoise_gpu_ms),
        "as_build_gpu_ms": st.used_gpu.then_some(st.build_gpu_ms),
        "as_refit_gpu_ms": st.used_gpu.then_some(st.refit_gpu_ms),
        "nn_overlap_window_ms": metal.then_some(st.nn_overlap_window_ms),
        "readback_cpu_ms": st.readback_cpu_ms,
        "temporal_cpu_ms": st.temporal_ms,
        "filter_host_ms": st.filter_host_ms,
        "reproject_host_ms": st.reproject_host_ms,
        "tone_post_host_ms": st.tone_ms,
        "render_cpu_ms": st.render_cpu_ms,
        "single_frame_gpu_host_ms": st.single_frame_gpu_ms,
        "ffmpeg_pipe_ms": st.write_ms,
        "ffmpeg_flush_ms": st.encoder_flush_ms,
    });
    serde_json::json!({
        "width": width, "height": height, "frames": st.frames_rendered, "requested_spp": spp,
        "uniform_spp": uniform_spp, "full_spp_frames": st.full_spp_frames,
        "sample_reuse_frames": st.sample_reuse_frames,
        "temporal_guide_spp": st.temporal_guide_spp, "temporal_guide_divisor": st.temporal_guide_divisor,
        "temporal_history_pixels": st.temporal_history_pixels,
        "temporal_min_history_pixels": st.temporal_min_history_pixels,
        "temporal_observation_paths": st.temporal_observation_paths,
        "temporal_guide_paths": st.temporal_guide_paths,
        "temporal_repair_paths": st.temporal_repair_paths,
        "temporal_motion_frames": st.temporal_motion_frames, "temporal_focus_pixels": st.temporal_focus_pixels,
        "temporal_base_spp": st.temporal_base_spp, "temporal_detail_spp": st.temporal_detail_spp,
        "denoiser": st.denoiser, "temporal_keys": st.temporal_keys, "temporal_interiors": st.temporal_interiors,
        "temporal_repaired_pixels": st.temporal_repaired_pixels, "temporal_repair_spp": st.temporal_repair_spp,
        "gpu": st.used_gpu || st.single_frame_gpu_frames > 0,
        // Retain the original host counters for neoblender-cli-v1 consumers.
        "trace_ms": st.trace_ms, "temporal_ms": st.temporal_ms, "ms": wall_ms,
        "timing": timing, "gpu_pipeline_slots": st.gpu_pipeline_slots,
        "schedule": st.schedule.map(|s| serde_json::json!({
            "selected_slots": s.selected_slots, "single_frames": s.single_frames,
            "dual_frames": s.dual_frames, "switches": s.switches,
            "comparisons": s.comparisons, "single_ms": s.single_ms, "dual_ms": s.dual_ms
        })),
        "cpu_frames": st.cpu_frames, "single_frame_gpu_frames": st.single_frame_gpu_frames,
        "static_reuse_frames": st.static_reuse_frames,
        "cpu_traced_frames": (spp.is_some() && st.cpu_frames == st.frames_rendered)
            .then(|| st.cpu_frames.saturating_sub(st.static_reuse_frames)),
        "studio_rasterized_frames": matches!(mode, VideoMode::Studio).then(|| st.cpu_frames.saturating_sub(st.static_reuse_frames)),
        "moving_glass_adaptive_frames": st.moving_glass_adaptive_frames,
        "moving_glass_full_frames": st.moving_glass_full_frames,
    })
}

fn blend_notes(st: &neoblender_bridge::CompileStats) -> String {
    let mut notes = String::new();
    for (name, count) in &st.editable_booleans {
        notes.push_str(&format!("EDITABLE[{name}]: {count} Boolean modifier(s)\n"));
    }
    for (name, reason) in &st.boolean_fallbacks {
        notes.push_str(&format!(
            "WARN[{name}]: saved evaluated mesh instead of Boolean stack ({reason})\n"
        ));
    }
    notes
}

fn cmd_eval_scene(args: &[String], ir: Option<neoblender_ir::Scene>, ir_out: Option<&str>) -> Result<(), String> {
    eval_returning_scene(args, ir, ir_out).map(drop)
}

// A capture can render a movie, then export the very same timeline.
// Return ownership after this pass instead of cloning the scene for each output.
fn eval_returning_scene(
    args: &[String],
    ir: Option<neoblender_ir::Scene>,
    ir_out: Option<&str>,
) -> Result<neoblender_ir::Scene, String> {
    eval_with_sheet(args, ir, None, ir_out)
}

fn eval_with_sheet(
    args: &[String],
    mut ir: Option<neoblender_ir::Scene>,
    sheet: Option<three::CaptureSheet>,
    ir_out: Option<&str>,
) -> Result<neoblender_ir::Scene, String> {
    use neoblender_render::video::VideoSampling;
    let t_total = Instant::now();
    let mut script_path: Option<String> = None;
    let mut outs: Vec<String> = Vec::new();
    let mut studio_out: Option<String> = None;
    let mut studio_view = StudioView::Quad;
    let mut studio_samples = None;
    let mut bake_materials = None;
    let mut filmstrip_out: Option<String> = None;
    let mut pathtrace_out: Option<String> = None;
    let mut lightmix_out: Option<String> = None;
    let mut exr_compression = None;
    let mut light_groups: Option<std::collections::BTreeMap<String, String>> = None;
    let mut blend_out: Option<String> = None;
    let mut cycles_out: Option<String> = None;
    let mut eevee_out: Option<String> = None;
    let mut svg_out: Option<String> = None;
    let mut mp4_out: Option<String> = None;
    let mut mp4_pathtrace = false;
    let mut shutter = 0.0f32;
    let mut motion_steps = 4u32;
    let mut no_temporal = false;
    let mut temporal_filter = None;
    let mut width = 800u32;
    let mut height = 600u32;
    let mut glass_samples: Option<u32> = None;
    let mut explicit_seed: Option<u32> = None;
    let mut samples: Option<u32> = None; // default: PREVIEW_SPP for the path tracer, BLENDER_SPP for Cycles/EEVEE
    let mut frame: Option<f64> = None;
    let mut no_denoise = false;
    let mut transparent = false;
    let mut look = ViewTransform::AgX;
    let mut exposure = 0.0f32;
    let mut look_given = false;
    let mut exposure_given = false;
    let mut quality: Option<String> = None;
    let mut shots_out: Option<String> = None;
    let mut lights_out: Option<String> = None;
    let mut shot_presets = String::from("all");
    let mut device = neoblender_render::RenderDevice::Auto;
    let mut do_lint = false;
    let mut guard = false;
    let json_out = json_mode();
    let mut mesh_only_glb = false;
    let mut include_cameras_glb = false;
    let mut glb_bake_ik = false;
    let mut glb_camera_specs = std::collections::BTreeMap::new();
    let mut region_arg: Option<String> = None;
    let mut over: Option<String> = None;
    let mut revert = false;

    let mut i = 0;
    while i < args.len() {
        if VALUE_FLAGS.contains(&args[i].as_str()) && (i + 1 == args.len() || args[i + 1].starts_with("--")) {
            return Err(format!("{} requires a value", args[i]));
        }
        match args[i].as_str() {
            "--out" | "-o" if i + 1 < args.len() => {
                outs.push(args[i + 1].clone());
                i += 2;
            }
            "--render" | "--studio" if i + 1 < args.len() => {
                studio_out = Some(args[i + 1].clone());
                i += 2;
            }
            "--bake-materials" if i + 1 < args.len() => {
                let side: u32 = parse_value("--bake-materials", &args[i + 1])?;
                neoblender_render::bake::validate_size(side)
                    .map_err(|e| format!("invalid value for --bake-materials: {e}"))?;
                bake_materials = Some(side);
                i += 2;
            }
            "--studio-samples" if i + 1 < args.len() => {
                let n: u32 = parse_value("--studio-samples", &args[i + 1])?;
                studio_samples =
                    Some(StudioSamples::try_from(n).map_err(|e| format!("invalid value for --studio-samples: {e}"))?);
                i += 2;
            }
            "--view" if i + 1 < args.len() => {
                studio_view = match args[i + 1].to_ascii_lowercase().as_str() {
                    "iso" => StudioView::Iso,
                    "cam" | "camera" => StudioView::Camera,
                    "front" => StudioView::Front,
                    "right" => StudioView::Right,
                    "left" => StudioView::Left,
                    "back" => StudioView::Back,
                    "top" => StudioView::Top,
                    "quad" => StudioView::Quad,
                    other => {
                        return Err(format!(
                            "invalid value '{other}' for --view; use quad|iso|cam|front|right|left|back|top"
                        ))
                    }
                };
                i += 2;
            }
            "--filmstrip" if i + 1 < args.len() => {
                filmstrip_out = Some(args[i + 1].clone());
                i += 2;
            }
            "--pathtrace" | "--pt" if i + 1 < args.len() => {
                pathtrace_out = Some(args[i + 1].clone());
                i += 2;
            }
            "--blend" if i + 1 < args.len() => {
                blend_out = Some(args[i + 1].clone());
                i += 2;
            }
            "--cycles" if i + 1 < args.len() => {
                cycles_out = Some(args[i + 1].clone());
                i += 2;
            }
            "--eevee" if i + 1 < args.len() => {
                eevee_out = Some(args[i + 1].clone());
                i += 2;
            }
            "--draw" | "--svg" if i + 1 < args.len() => {
                svg_out = Some(args[i + 1].clone());
                i += 2;
            }
            "--mp4" if i + 1 < args.len() => {
                mp4_out = Some(args[i + 1].clone());
                i += 2;
            }
            "--mp4-range" => i += 2, // Checked by movie_plan against the evaluated timeline.
            "--mp4-pathtrace" => {
                mp4_pathtrace = true;
                i += 1;
            }
            "--shutter" if i + 1 < args.len() => {
                shutter = parse_value(&args[i], &args[i + 1])?;
                i += 2;
            }
            "--motion-steps" if i + 1 < args.len() => {
                motion_steps = parse_value(&args[i], &args[i + 1])?;
                i += 2;
            }
            flag @ ("--temporal-filter" | "--temporal-filter=centered") => {
                if temporal_filter.replace(flag).is_some_and(|prior| prior != flag) {
                    return Err("choose either --temporal-filter or --temporal-filter=centered".into());
                }
                i += 1;
            }
            "--no-temporal" => {
                no_temporal = true;
                i += 1;
            }
            "--width" | "-W" if i + 1 < args.len() => {
                width = parse_value(&args[i], &args[i + 1])?;
                i += 2;
            }
            "--height" | "-H" if i + 1 < args.len() => {
                height = parse_value(&args[i], &args[i + 1])?;
                i += 2;
            }
            "--seed" => {
                if explicit_seed.is_some() {
                    return Err("--seed expects one unsigned 32-bit number".into());
                }
                explicit_seed = Some(parse_value(&args[i], &args[i + 1])?);
                i += 2;
            }
            "--glass-samples" if i + 1 < args.len() => {
                glass_samples = Some(parse_value(&args[i], &args[i + 1])?);
                i += 2;
            }
            "--samples" | "-s" if i + 1 < args.len() => {
                samples = Some(parse_value(&args[i], &args[i + 1])?);
                i += 2;
            }
            "--frame" | "-f" if i + 1 < args.len() => {
                frame = Some(parse_value(&args[i], &args[i + 1])?);
                i += 2;
            }
            "--transparent" => {
                transparent = true;
                i += 1;
            }
            "--no-denoise" => {
                no_denoise = true;
                i += 1;
            }
            "--agx-lut" | "--contact-shadow" => i += 2, // validated with the output plan below
            "--look" | "--view-transform" if i + 1 < args.len() => {
                look = ViewTransform::from_str_loose(&args[i + 1]).ok_or_else(|| {
                    format!(
                        "unknown view transform '{}' (agx|agx-punchy|neutral|standard|aces-three)",
                        args[i + 1]
                    )
                })?;
                look_given = true;
                i += 2;
            }
            "--exposure" if i + 1 < args.len() => {
                exposure = parse_value(&args[i], &args[i + 1])?;
                exposure_given = true;
                i += 2;
            }
            "--shots" if i + 1 < args.len() => {
                shots_out = Some(args[i + 1].clone());
                i += 2;
            }
            "--exr-compression" => {
                exr_compression = Some(relight::Compression::parse(&args[i + 1])?);
                i += 2;
            }
            "--lightmix" => {
                lightmix_out = Some(args[i + 1].clone());
                i += 2;
            }
            "--light-groups" => {
                light_groups = Some(
                    serde_json::from_str(&args[i + 1])
                        .map_err(|_| "--light-groups expects a JSON object mapping light ids to group names")?,
                );
                i += 2;
            }
            "--lights" if i + 1 < args.len() => {
                lights_out = Some(args[i + 1].clone());
                i += 2;
            }
            "--presets" if i + 1 < args.len() => {
                shot_presets = args[i + 1].clone();
                i += 2;
            }
            "--quality" if i + 1 < args.len() => {
                let q = args[i + 1].to_ascii_lowercase();
                if neoblender_render::quality_samples(&q).is_none() {
                    return Err(format!("--quality expects draft|preview|final, got `{}`", args[i + 1]));
                }
                quality = Some(q);
                i += 2;
            }
            "--device" if i + 1 < args.len() => {
                device = neoblender_render::RenderDevice::parse(&args[i + 1])
                    .ok_or_else(|| format!("--device expects auto|cpu|gpu, got `{}`", args[i + 1]))?;
                i += 2;
            }
            "--require-expect" => {
                guard = true;
                i += 1;
            }
            "--lint" => {
                do_lint = true;
                i += 1;
            }
            "--mesh-only-glb" => {
                mesh_only_glb = true;
                i += 1;
            }
            "--include-cameras-glb" => {
                include_cameras_glb = true;
                i += 1;
            }
            "--glb-bake-ik" => {
                glb_bake_ik = true;
                i += 1;
            }
            "--glb-camera-specs" if i + 1 < args.len() => {
                glb_camera_specs = serde_json::from_str(&args[i + 1]).map_err(|e| format!("camera specs: {e}"))?;
                i += 2;
            }
            "--region" if i + 1 < args.len() => {
                region_arg = Some(args[i + 1].clone());
                i += 2;
            }
            "--over" if i + 1 < args.len() => {
                over = Some(args[i + 1].clone());
                i += 2;
            }
            "--revert" => {
                revert = true;
                i += 1;
            }
            "--json" => {
                i += 1;
            }
            flag if flag.starts_with('-') && flag != "-" => {
                return Err(eval_argument_error(flag));
            }
            p if script_path.is_none() && ir.is_none() => {
                script_path = Some(p.to_string());
                i += 1;
            }
            other => return Err(eval_argument_error(other)),
        }
    }
    if width == 0
        || height == 0
        || samples == Some(0)
        || motion_steps == 0
        || !shutter.is_finite()
        || !exposure.is_finite()
        || frame.is_some_and(|f| !f.is_finite())
    {
        return Err("invalid value: dimensions, samples, and motion steps must be positive; frame/exposure/shutter must be finite".into());
    }
    if studio_samples.is_some() && studio_out.is_none() && filmstrip_out.is_none() {
        return Err("--studio-samples requires --render or --filmstrip".into());
    }
    if bake_materials.is_some()
        && !outs
            .iter()
            .any(|p| readback::Format::of(Path::new(p)) == Some(readback::Format::Glb))
    {
        return Err("--bake-materials requires --out <file.glb>".into());
    }
    let studio_samples = studio_samples.unwrap_or_default();
    if studio_out.is_some()
        || mp4_out.is_some()
        || pathtrace_out.is_some() && !revert
        || shots_out.is_some()
        || lights_out.is_some()
        || lightmix_out.is_some()
    {
        requests::check_image(width.max(2), height.max(2))?;
    }
    let (cell_w, cell_h) = ((width / 3).max(200), (height / 3).max(150));
    if filmstrip_out.is_some() {
        requests::check_image(cell_w * 3, cell_h * 3)?;
    }
    if let Some(file) = lightmix_out.as_ref() {
        if region_arg.is_some() || revert {
            return Err("--lightmix requires a full frame without --region or --revert".into());
        }
        if !file.to_ascii_lowercase().ends_with(".exr") {
            return Err("--lightmix needs a distinct .exr output path".into());
        }
    } else if light_groups.is_some() {
        return Err("--light-groups requires --lightmix".into());
    } else if exr_compression.is_some() {
        return Err("--exr-compression requires --lightmix".into());
    }
    if (region_arg.is_some() || revert) && pathtrace_out.is_none() {
        return Err("--region and --revert work on a path-traced still: add --pathtrace <out.png>".into());
    }
    if over.is_some() && region_arg.is_none() {
        return Err("--over names the last render a --region render is laid into; add --region x,y,w,h".into());
    }
    if revert && args.iter().any(|arg| arg == "--mp4-range") {
        return Err("--mp4-range cannot be combined with --revert".into());
    }
    let background = requests::film_background(
        transparent,
        requests::contact_arg(args)?,
        pathtrace_out.is_some() && lightmix_out.is_none() && !revert,
        &mut device,
    )?;
    let film_details = |mut details: serde_json::Value| {
        if let Some(shadow) = background.contact_shadow() {
            details["contact_shadow"] = serde_json::json!(shadow);
        }
        details
    };
    if temporal_filter.is_some() && (revert || !mp4_pathtrace || mp4_out.is_none()) {
        return Err("--temporal-filter requires --mp4 and --mp4-pathtrace".into());
    }
    if guard && revert {
        return Err("--require-expect requires a scene, incompatible with --revert".into());
    }
    // Render and bpy plan their additional files at the call site,
    // before splitting a capture into multiple rendering commands.
    if ir.is_none() {
        destinations::scene(script_path.as_deref().filter(|p| *p != "-"), args, None)?;
    }
    let write_ir = |scene: &neoblender_ir::Scene| -> Result<(), String> {
        if let Some(path) = ir_out {
            std::fs::write(path, serde_json::to_vec(scene).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
            artifact(Path::new(path), "ir", serde_json::json!({}));
        }
        Ok(())
    };
    let table = agx::source(args)?;
    if revert {
        if table.is_some() {
            return Err("--agx-lut requires a new render and cannot be combined with --revert".into());
        }
        if explicit_seed.is_some() {
            return Err("--seed requires a new render and cannot be combined with --revert".into());
        }
        if glass_samples.is_some() {
            return Err("--glass-samples requires a new render and cannot be combined with --revert".into());
        }
        // Put the pixels of the last region render back; the scene is not evaluated.
        if region_arg.is_some() {
            return Err("--revert undoes the last --region render; use one or the other".into());
        }
        // Native bpy can export its captured IR even when only reverting a still.
        if let Some(scene) = &ir {
            write_ir(scene)?;
        }
        let p = pathtrace_out.as_deref().unwrap_or_default();
        let t = Instant::now();
        let r = neoblender_render::region::revert(Path::new(p))?;
        artifact(
            Path::new(p),
            "pathtrace",
            serde_json::json!({"reverted":[r.x, r.y, r.w, r.h],"prev":neoblender_render::region::prev_path(Path::new(p)),"ms":t.elapsed().as_secs_f64()*1000.0}),
        );
        if !json_out {
            println!(
                "REVERT {p}: region {},{} {}x{} put back (--revert again lays the region in again)",
                r.x, r.y, r.w, r.h
            );
        }
        return Ok(ir.unwrap_or_default());
    }
    let region = region_arg
        .as_deref()
        .map(|r| neoblender_render::region::parse_region(r, width, height))
        .transpose()?;
    if region.is_some() {
        neoblender_render::region::validate_region_effects()?;
    }
    if samples.is_none() {
        samples = quality.as_deref().and_then(neoblender_render::quality_samples);
    }
    let pt_samples = samples.unwrap_or(neoblender_render::PREVIEW_SPP);
    let trace_requested =
        pathtrace_out.is_some() || lightmix_out.is_some() || lights_out.is_some() || mp4_out.is_some() && mp4_pathtrace;
    if explicit_seed.is_some() {
        if !trace_requested {
            return Err("--seed requires --pathtrace, --lightmix, --lights or --mp4-pathtrace".into());
        }
        if mp4_pathtrace && no_temporal {
            return Err("--seed expects a fixed sequence, incompatible with --no-temporal".into());
        }
    }
    let gpu_native = (pathtrace_out.is_some() || mp4_pathtrace) && lights_out.is_none() && lightmix_out.is_none();
    let seed = requests::sampling_seed(explicit_seed, &mut device, gpu_native)?;
    if glass_samples.is_some() && !trace_requested {
        return Err("--glass-samples requires --pathtrace, --lightmix, --lights or --mp4-pathtrace".into());
    }
    if let Some(path) = table {
        if pathtrace_out.is_none()
            && lights_out.is_none()
            && shots_out.is_none()
            && !(mp4_out.is_some() && mp4_pathtrace)
        {
            return Err("--agx-lut requires --pathtrace, --lights, --shots or --mp4-pathtrace".into());
        }
        agx::load(path)?;
    }
    let glass_samples = requests::glass_budget(glass_samples, pt_samples, "--glass-samples", &mut device)?;
    if glass_samples > 0 && !json_out {
        println!("CPU tracing with {pt_samples} base samples and {glass_samples} on visible glass");
    }
    let vopts = VideoOptions {
        shutter,
        motion_steps,
        temporal_stability: !no_temporal,
    };
    // Validate exactly the policy passed to the encoder, including GPU seeds and
    // unseeded explicit devices, before prewarming or writing any companion file.
    let traced_movie = mp4_out.is_some() && mp4_pathtrace;
    let traced_still = pathtrace_out.is_some() || lightmix_out.is_some() || lights_out.is_some() || shots_out.is_some();
    let (movie_mode, movie_policy) = if traced_movie {
        let (samples, default_policy) = movie_sampling(samples)?;
        let mode = VideoMode::PathTrace {
            samples,
            denoise: !no_denoise,
        };
        let policy = match (temporal_filter, explicit_seed) {
            (Some("--temporal-filter=centered"), seed) => VideoSampling::CpuCentered { seed, glass_samples },
            (Some(_), seed) => VideoSampling::CpuReproject { seed, glass_samples },
            (None, Some(seed)) if device == neoblender_render::RenderDevice::Gpu => VideoSampling::GpuSeeded(seed),
            (None, Some(seed)) => VideoSampling::CpuSeeded { seed, glass_samples },
            (None, None) if glass_samples > 0 => VideoSampling::CpuGlass(glass_samples),
            _ => default_policy,
        };
        // An explicit GPU movie also needs the evaluated scene to check bloom.
        // Keep automatic startup overlapped with evaluation as before.
        if device != neoblender_render::RenderDevice::Gpu {
            policy.validate_filter(width, height, mode, vopts, device)?;
            if temporal_filter.is_some() {
                device = neoblender_render::RenderDevice::Cpu;
            }
            if device != neoblender_render::RenderDevice::Cpu {
                neoblender_render::prepare_persistent();
            }
        }
        (mode, policy)
    } else {
        if traced_still {
            requests::check_still_device(device)?;
        }
        (VideoMode::Studio, VideoSampling::Preview)
    };
    // Overlap Metal start-up (~17 ms) with script evaluation.
    if !traced_movie && pathtrace_out.is_some() && device != neoblender_render::RenderDevice::Cpu {
        neoblender_render::pathtracer::prewarm_gpu_for_still(
            !no_denoise,
            pt_samples,
            (width as usize).saturating_mul(height as usize),
        );
    }

    let (captured_sheet, sheet_time) = match (sheet, ir.as_mut()) {
        (Some(capture), Some(scene)) => {
            let t = Instant::now();
            let image = capture.render(scene, cell_w, cell_h, studio_samples)?;
            (Some(image), t.elapsed())
        }
        _ => (None, std::time::Duration::ZERO),
    };
    let t_eval = Instant::now();
    let mut session = SceneSession::new();
    let mut script_src: Option<String> = None;
    let mut summary = if let Some(scene) = ir {
        // This pass consumes a complete IR and has no subsequent edit.
        // A persistent observation would also fingerprint every attribute
        // and retain the animation tracks to diff the next revision.
        session.scene = scene;
        neoblender_ir::SceneSummary::from_scene(&session.scene)
    } else {
        let src = match script_path.as_deref() {
            None | Some("-") => {
                let mut s = String::new();
                std::io::stdin()
                    .read_to_string(&mut s)
                    .map_err(|e| format!("read stdin: {}", e))?;
                s
            }
            Some(p) => std::fs::read_to_string(p).map_err(|e| format!("read {}: {}", p, e))?,
        };

        let r = session.eval_script(&src, true).map_err(|e| format!("DSL: {e}"))?;
        script_src = Some(src);
        r.0
    };
    let eval_ms = t_eval.elapsed().as_secs_f64() * 1000.0;
    let movie = movie_plan(&session.scene.timeline, args)?;
    if let Some(path) = mp4_out
        .as_deref()
        .filter(|_| mp4_pathtrace && device == neoblender_render::RenderDevice::Gpu)
    {
        if session.scene.environment.bloom.is_some() {
            return Err("GPU animation does not support bloom. Disable bloom or use --device cpu.".into());
        }
        let range = movie.as_ref().ok_or("missing path-traced movie range")?;
        neoblender_render::video::validate_gpu_shutter(&session.scene, range, movie_mode, vopts)?;
        movie_policy.validate_filter(width, height, movie_mode, vopts, device)?;
        neoblender_render::pathtracer::validate_gpu_visibility(&session.scene, device)?;
        requests::check_gpu_movie_size(
            (width, height),
            movie_mode,
            vopts,
            &session.scene,
            range,
            Path::new(path),
        )?;
        neoblender_render::prepare_persistent();
    } else if traced_still {
        neoblender_render::pathtracer::validate_gpu_visibility(&session.scene, device)?;
    }
    write_ir(&session.scene)?;
    let eval_frame_num = frame.unwrap_or(session.scene.timeline.start_frame as f64);
    let cached = std::cell::OnceCell::new();
    let current = || cached.get_or_init(|| evaluate_frame(&session.scene, eval_frame_num));
    let explicit = frame.map(|requested| {
        let ev = current();
        summary.set_frame_bounds(ev);
        report_field("frame", serde_json::json!(requested));
        ev
    });
    // Watchers get the scene as soon as it is built, then each path-traced / Cycles / EEVEE still once it is
    // written (at the end of this command).
    let mut live_tap = live::LiveTap::from_env_cli();
    if let Some(tap) = live_tap.as_mut() {
        let code = match script_path.as_deref() {
            Some(p) if p != "-" => std::fs::read_to_string(p).unwrap_or_default(),
            _ => String::new(),
        };
        let args = serde_json::json!({"code": code, "argv": args,"frame":eval_frame_num});
        let t_call = live::now_ms() - t_eval.elapsed().as_secs_f64() * 1000.0;
        let text = summary.to_compact_text();
        tap.emit(
            live::Call {
                iface: "cli",
                tool: "eval",
                args: &args,
                ok: true,
                text: &text,
                t_call,
                image: None,
            },
            &session.scene,
        );
    }
    // When the outputs (and so any still) started: a still's frame says how long it took.
    let t_outputs = live::now_ms();

    if do_lint {
        // Framing for the picture this command renders (-W / -H, default 800 x 600).
        let lint = session.lint_at(current(), true, width as f64 / height.max(1) as f64);
        let ltxt = lint.to_compact_text();
        report_field(
            "lint",
            serde_json::json!({"clean": lint.is_clean(), "text": ltxt, "report":lint}),
        );
        if !ltxt.is_empty() && !json_out {
            println!("LINT:\n{}", ltxt);
        } else if !json_out {
            println!("LINT: CLEAN");
        }
    }

    // A check's own frame takes priority over the requested output frame.
    // With --require-expect, refuse all outputs before the first write.
    let t_expect = Instant::now();
    let expectation = if session.expectations().is_empty() {
        None
    } else {
        session.verify_at(current())
    };
    if let Some(rep) = &expectation {
        let text = rep.to_compact_text();
        let mut v = serde_json::json!(rep);
        v["text"] = serde_json::json!(text);
        v["ms"] = serde_json::json!(t_expect.elapsed().as_secs_f64() * 1000.0);
        report_field("expect", v);
        if !json_out && (!guard || rep.all_passed()) {
            println!("{text}");
        }
    }

    report_field("summary", serde_json::json!(&summary));
    report_field("eval_ms", serde_json::json!(eval_ms));
    // What the script asked for but did not fully get (e.g. textures / extensions `load()` could not import).
    if !session.warnings().is_empty() {
        report_field("warnings", serde_json::json!(session.warnings()));
        if !json_out {
            for w in session.warnings() {
                eprintln!("WARN: {w}");
            }
        }
    }
    if guard {
        neoblender_dsl::require_expect(expectation.as_ref())?;
    }
    // The scene's own grade (e.g. from shot(...)) unless the command line chose a view or an exposure.
    if let Some(g) = &session.scene.environment.grade {
        if !look_given {
            if let Some(v) = g.view.as_deref().and_then(ViewTransform::from_str_loose) {
                look = v;
            }
        }
        if !exposure_given {
            if let Some(e) = g.exposure {
                exposure = e;
            }
        }
    }
    if table.is_some() && shots_out.is_none() && !agx::applies(look) {
        return Err("--agx-lut requires the agx or agx-punchy view".into());
    }
    let _core = neoblender_render::studio_render_scope(&session.scene);
    // The scene's pinned clamp / glossy filter, before any render reads the integrator switches.
    neoblender_render::apply_render_settings(&session.scene);
    for out_str in &outs {
        let p = Path::new(out_str);
        // The scene handed to a mesh exporter, read back against the written file below.
        let mut exported: Option<std::borrow::Cow<neoblender_ir::Scene>> = None;
        let mut details = serde_json::json!({});
        if p.extension().is_some_and(|e| e.eq_ignore_ascii_case("blend")) {
            let b = BlenderBridge::discover(None)?;
            b.ensure_running()?;
            let ev = current();
            let bscene = prepare_scene_for_blender(&session.scene, ev, width as f64 / height.max(1) as f64);
            let st = b.compile_to_blend(&bscene, p)?;
            details = blend_details(&st);
            if !json_out {
                print!("{}", blend_notes(&st));
                println!(
                    "EXPORT {}: native .blend ({} objs, {:.1}ms)",
                    out_str, st.objects, st.compile_ms
                );
            }
        } else {
            let info = if mesh_only_glb && readback::Format::of(p) == Some(readback::Format::Glb) {
                // Blender's bpy.ops.export_scene.gltf defaults to no cameras/lights.
                // Keep them in the native IR and render, but preserve export semantics.
                // Like Blender, an armature without an action exports at rest unless
                // the source export asked for export_bake_animation.
                let mut mesh_scene = if glb_bake_ik {
                    neoblender_kernel::try_scene_for_glb(&session.scene)?.into_owned()
                } else {
                    session.scene.clone()
                };
                mesh_scene.lights.clear();
                if !include_cameras_glb {
                    mesh_scene.cameras.clear();
                    mesh_scene.animations.retain(|track| !track.channel.is_camera());
                }
                if let Some(n) = bake_materials {
                    mesh_scene =
                        neoblender_render::bake::materials(std::borrow::Cow::Owned(mesh_scene), n)?.into_owned();
                }
                let size = neoblender_export::glb::export_glb_with_camera_specs(&mesh_scene, p, &glb_camera_specs)?;
                exported = Some(std::borrow::Cow::Owned(mesh_scene));
                format!("Exported GLB ({} bytes) to {}", size, p.display())
            } else {
                let (info, prepared) = export_native(
                    &session.scene,
                    p,
                    explicit,
                    bake_materials,
                    width as f64 / height as f64,
                )?;
                exported = Some(prepared);
                info
            };
            if !json_out {
                println!("EXPORT {}: {}", out_str, info);
            }
        }
        if readback::Format::of(p) == Some(readback::Format::Glb) {
            if let Some(side) = bake_materials {
                details["bake_materials"] = serde_json::json!(side);
            }
        }
        artifact(p, p.extension().and_then(|e| e.to_str()).unwrap_or("export"), details);
        // Read the written file back (.glb / .obj / .stl / .3mf): silent when it matches the scene.
        if let Some(rb) = exported.and_then(|s| readback::read_back_from(&s, &session.scene, p, explicit)) {
            artifact_field(p, "readback", rb.to_json(out_str));
            if !json_out {
                for line in rb.lines(out_str) {
                    println!("{line}");
                }
            }
        }
    }

    if let Some(ref p) = studio_out {
        let t = Instant::now();
        let ev = current();
        let img = render_studio_sampled(
            &session.scene,
            ev,
            &StudioOptions {
                width,
                height,
                view: studio_view,
                ..StudioOptions::default()
            },
            studio_samples,
        );
        img.save_png(Path::new(p))?;
        artifact(
            Path::new(p),
            "studio",
            serde_json::json!({"width":img.width,"height":img.height,"studio_samples":studio_samples as u32,"ms":t.elapsed().as_secs_f64()*1000.0}),
        );
        if !json_out {
            println!(
                "STUDIO {}: {}x{} in {:.2}ms",
                p,
                width,
                height,
                t.elapsed().as_secs_f64() * 1000.0
            );
        }
    }

    if let Some(ref p) = filmstrip_out {
        let t = Instant::now();
        let img =
            captured_sheet.unwrap_or_else(|| render_timeline_filmstrip(&session.scene, cell_w, cell_h, studio_samples));
        img.save_png(Path::new(p))?;
        artifact(
            Path::new(p),
            "filmstrip",
            serde_json::json!({"width":img.width,"height":img.height,"studio_samples":studio_samples as u32}),
        );
        if !json_out {
            println!(
                "FILMSTRIP {}: 3x3 ({}x{}) in {:.2}ms",
                p,
                img.width,
                img.height,
                (sheet_time + t.elapsed()).as_secs_f64() * 1000.0
            );
        }
    }

    let blender_samples = samples.unwrap_or(neoblender_render::BLENDER_SPP);
    if let (Some(p), Some(region)) = (&pathtrace_out, region) {
        let t = Instant::now();
        let ev = current();
        let opts = PathTraceOptions {
            width,
            height,
            samples: pt_samples,
            glass_samples,
            seed,
            denoise: !no_denoise,
            view: look,
            exposure,
            device,
            ..PathTraceOptions::default()
        };
        let r = neoblender_render::region::render_over_with_background(
            &session.scene,
            ev,
            &opts,
            region,
            Path::new(p),
            over.as_deref().map(Path::new),
            background,
        )?;
        let (st, win) = (&r.stats, r.window);
        traced_artifact(
            Path::new(p),
            "pathtrace",
            film_details(
                serde_json::json!({"width":width,"height":height,"requested_spp":pt_samples,"transparent":transparent,"device":st.device,"trace_ms":st.trace_ms,"denoise_ms":st.denoise_ms,"denoiser":st.denoiser,"ms":t.elapsed().as_secs_f64()*1000.0,
                "region":[region.x, region.y, region.w, region.h],"traced":[win.x, win.y, win.w, win.h],"margin":r.margin,"changed_pixels":r.changed,"over":r.base,"prev":r.prev,"denoise_scale_reused":r.recorded,"warnings":r.warnings}),
            ),
            glass_samples,
            explicit_seed,
            Some(opts.view),
        );
        if !json_out {
            for w in &r.warnings {
                eprintln!("WARN: {w}");
            }
            println!(
                "PATHTRACE {p}: region {},{} {}x{} of {width}x{height} laid over {} ({} px changed) in {:.1}ms (traced {}x{} with a {} px margin, trace {:.1}ms on {}, denoise {:.1}ms via {}); replaced pixels kept in {} (--revert puts them back)",
                region.x,
                region.y,
                region.w,
                region.h,
                r.base.display(),
                r.changed,
                t.elapsed().as_secs_f64() * 1000.0,
                win.w,
                win.h,
                r.margin,
                st.trace_ms,
                st.device,
                st.denoise_ms,
                st.denoiser,
                r.prev.display()
            );
        }
    } else if let Some(ref path) = lightmix_out {
        let opts = PathTraceOptions {
            width,
            height,
            samples: pt_samples,
            glass_samples,
            seed,
            denoise: !no_denoise,
            view: look,
            exposure,
            device,
            ..PathTraceOptions::default()
        };
        relight::capture(
            &session.scene,
            eval_frame_num,
            &opts,
            &light_groups.unwrap_or_default(),
            exr_compression.unwrap_or_default(),
            Path::new(path),
            pathtrace_out.as_deref().map(Path::new),
        )?;
    } else if let Some(ref p) = pathtrace_out {
        let samples = pt_samples;
        let t = Instant::now();
        let ev = current();
        let opts = PathTraceOptions {
            width,
            height,
            samples,
            glass_samples,
            seed,
            denoise: !no_denoise,
            view: look,
            exposure,
            device,
            ..PathTraceOptions::default()
        };
        let (img, st) = background.render(&session.scene, ev, &opts)?;
        let encode_start = Instant::now();
        img.save_png(Path::new(p))?;
        // What a later `--region` render over this picture must match (a small file in the cache).
        neoblender_render::region::remember_with_background(&img, &session.scene, ev, &opts, &st, background);
        traced_artifact(
            Path::new(p),
            "pathtrace",
            film_details(
                serde_json::json!({"width":width,"height":height,"requested_spp":samples,"transparent":transparent,"device":st.device,"trace_ms":st.trace_ms,"denoise_ms":st.denoise_ms,"denoiser":st.denoiser,"ms":t.elapsed().as_secs_f64()*1000.0}),
            ),
            glass_samples,
            explicit_seed,
            Some(opts.view),
        );
        if neoblender_ir::envvar::var_os("DEBUG").is_some() {
            eprintln!(
                "hb: png encode/write {:7.2} ms",
                encode_start.elapsed().as_secs_f64() * 1e3
            );
        }
        if !json_out {
            println!(
                "PATHTRACE {}: {}x{} {}spp in {:.1}ms (trace {:.1}ms on {}, denoise {:.1}ms via {})",
                p,
                width,
                height,
                samples,
                t.elapsed().as_secs_f64() * 1000.0,
                st.trace_ms,
                st.device,
                st.denoise_ms,
                st.denoiser
            );
        }
    }

    if let Some(ref p) = shots_out {
        let t = Instant::now();
        let presets = studio_shots::parse_presets(&shot_presets)?;
        let cols = if presets.len() > 4 { 3 } else { 2 };
        let spp = samples.unwrap_or_else(|| neoblender_render::quality_samples("draft").unwrap_or(4));
        let (cw, ch) = ((width / 2).max(64), (height / 2).max(36));
        let (sheet, cells) = studio_shots::contact_sheet(&session, &presets, cw, ch, spp, cols)?;
        sheet.save_png(Path::new(p))?;
        let order: Vec<serde_json::Value> = cells
            .iter()
            .map(|c| serde_json::json!({"preset": c.preset, "ms": c.ms}))
            .collect();
        artifact(
            Path::new(p),
            "shots",
            serde_json::json!({"cells": order, "cell": [cw, ch], "cols": cols, "spp": spp, "ms": t.elapsed().as_secs_f64() * 1000.0}),
        );
        if !json_out {
            let names: Vec<&str> = cells.iter().map(|c| c.preset.as_str()).collect();
            println!(
                "SHOTS {p}: {} ({}x{} each, {} spp) in {:.0}ms; pick one: shot(\"<preset>\", subject=...)",
                names.join(", "),
                cw,
                ch,
                spp,
                t.elapsed().as_secs_f64() * 1000.0
            );
        }
    }

    if let Some(ref p) = lights_out {
        let t = Instant::now();
        let spp = samples.unwrap_or(neoblender_render::PREVIEW_SPP);
        let (cw, ch) = ((width / 2).max(64), (height / 2).max(36));
        let opts = PathTraceOptions {
            width: cw,
            height: ch,
            samples: spp,
            glass_samples,
            seed,
            denoise: !no_denoise,
            view: look,
            exposure,
            device,
            ..PathTraceOptions::default()
        };
        // The capture: the script again with every light of each shot on (dormant ones too, such as the top-lit
        // balance's overhead), so every balance relights from the one trace.
        let (capture, specs) = match &script_src {
            Some(src) => {
                let mut cap = SceneSession::new();
                cap.set_shot_capture(true);
                cap.eval_script(src, true).map_err(|e| format!("DSL: {e}"))?;
                let specs = cap.shot_specs();
                (cap.scene, specs)
            }
            None => (session.scene.clone(), Vec::new()),
        };
        let (sheet, cells, capture_ms) = studio_shots::light_sheet(&capture, &specs, eval_frame_num, &opts, 3)?;
        sheet.save_png(Path::new(p))?;
        let list: Vec<serde_json::Value> = cells
            .iter()
            .map(|c| serde_json::json!({"label": c.label, "balance": c.balance, "gains": c.gains}))
            .collect();
        traced_artifact(
            Path::new(p),
            "lights",
            serde_json::json!({"cells": list, "cell": [cw, ch], "spp": spp, "capture_ms": capture_ms, "ms": t.elapsed().as_secs_f64() * 1000.0}),
            glass_samples,
            explicit_seed,
            Some(opts.view),
        );
        if !json_out {
            let names: Vec<&str> = cells.iter().map(|c| c.balance).collect();
            println!(
                "LIGHTS {p}: {} from one trace ({}x{} each, {} spp) in {:.0}ms (capture {:.0}ms); keep one with shot(..., balance=\"<name>\")",
                names.join(", "),
                cw,
                ch,
                spp,
                t.elapsed().as_secs_f64() * 1000.0,
                capture_ms
            );
        }
    }

    if let Some(ref p) = svg_out {
        let t = Instant::now();
        let ev = current();
        let svg = render_blueprint_svg(&session.scene, ev, 1200, 900);
        std::fs::write(p, svg).map_err(|e| format!("write svg: {}", e))?;
        artifact(Path::new(p), "svg", serde_json::json!({}));
        if !json_out {
            println!("SVG {}: {:.2}ms", p, t.elapsed().as_secs_f64() * 1000.0);
        }
    }

    if let (Some(p), Some(range)) = (&mp4_out, movie) {
        let t = Instant::now();
        let bounds = [*range.frames().start(), *range.frames().end()];
        let st = neoblender_render::video::render_timeline_mp4_with_sampling(
            &session.scene,
            range,
            width,
            height,
            movie_mode,
            vopts,
            device,
            look,
            exposure,
            movie_policy,
            Path::new(p),
        )?;
        let wall_ms = t.elapsed().as_secs_f64() * 1000.0;
        if json_out {
            let mut details = video_details(&st, width, height, movie_mode, wall_ms);
            details["frame_range"] = serde_json::json!(bounds);
            if let Some(flag) = temporal_filter {
                let centered = flag == "--temporal-filter=centered";
                details["temporal_filter"] = serde_json::json!(if centered { "cpu-centered" } else { "cpu-reproject" });
                details["cpu_preroll_frames"] = serde_json::json!(st.cpu_preroll_frames);
                details["cpu_filter_reuse_frames"] = serde_json::json!(st.cpu_filter_reuse_frames);
                if centered {
                    details["cpu_postroll_frames"] = serde_json::json!(st.cpu_postroll_frames);
                }
            }
            traced_artifact(
                Path::new(p),
                "mp4",
                details,
                if mp4_pathtrace { glass_samples } else { 0 },
                explicit_seed.filter(|_| mp4_pathtrace),
                mp4_pathtrace.then_some(look),
            );
        } else {
            println!(
                "VIDEO {p}: {} frames ({width}x{height}) in {wall_ms:.1}ms",
                st.frames_rendered
            );
            if st.used_gpu {
                println!(
                    "  GPU trace {:.1}ms, denoise/post {:.1}ms, host geometry {:.1}ms, slot wait {:.1}ms (stages may overlap)",
                    st.trace_gpu_ms, st.denoise_gpu_ms, st.geometry_update_ms(), st.slot_wait_ms
                );
            }
        }
    }

    if blend_out.is_some() || cycles_out.is_some() || eevee_out.is_some() {
        let b = BlenderBridge::discover(None)?;
        b.ensure_running()?;
        let ev = current();
        let bscene = prepare_scene_for_blender(&session.scene, ev, width as f64 / height.max(1) as f64);
        if let Some(ref p) = blend_out {
            let st = b.compile_to_blend(&bscene, Path::new(p))?;
            artifact(Path::new(p), "blend", blend_details(&st));
            if !json_out {
                print!("{}", blend_notes(&st));
                println!(
                    "BLEND {}: {} objs, {} mats, {} rigs, {} actions in {:.1}ms",
                    p, st.objects, st.materials, st.rigs, st.actions, st.compile_ms
                );
            }
        }
        if let Some(ref p) = cycles_out {
            let st = b.render_still(
                Some(&bscene),
                Path::new(p),
                BlenderEngine::Cycles,
                width,
                height,
                blender_samples,
                eval_frame_num as u32,
            )?;
            artifact(
                Path::new(p),
                "cycles",
                serde_json::json!({"width":width,"height":height,"requested_spp":blender_samples,"device":st.device,"ms":st.render_ms}),
            );
            if !json_out {
                println!(
                    "CYCLES {}: {}x{} {}spp device={} in {:.1}ms",
                    p, width, height, blender_samples, st.device, st.render_ms
                );
            }
        }
        if let Some(ref p) = eevee_out {
            let st = b.render_still(
                Some(&bscene),
                Path::new(p),
                BlenderEngine::Eevee,
                width,
                height,
                blender_samples,
                eval_frame_num as u32,
            )?;
            artifact(
                Path::new(p),
                "eevee",
                serde_json::json!({"width":width,"height":height,"requested_spp":blender_samples,"device":st.device,"ms":st.render_ms}),
            );
            if !json_out {
                println!("EEVEE {}: {}x{} in {:.1}ms", p, width, height, st.render_ms);
            }
        }
    }

    if let Some(mut tap) = live_tap {
        let stills = [
            ("pathtrace", &pathtrace_out, pt_samples),
            ("cycles", &cycles_out, blender_samples),
            ("eevee", &eevee_out, blender_samples),
        ];
        for (mode, out, spp) in stills {
            let Some(p) = out.as_deref() else { continue };
            let Some(photo) = live::photo_at(Path::new(p)) else {
                continue;
            };
            let args = serde_json::json!({"mode": mode, "width": width, "height": height, "samples": spp, "out": p,"frame":eval_frame_num});
            tap.emit(
                live::Call {
                    iface: "cli",
                    tool: "render",
                    args: &args,
                    ok: true,
                    text: "",
                    t_call: t_outputs,
                    image: Some(&photo),
                },
                &session.scene,
            );
        }
        tap.finish(std::time::Duration::from_millis(300));
    }
    if json_out {
        report_field("total_ms", serde_json::json!(t_total.elapsed().as_secs_f64() * 1000.0));
    } else {
        print!("{}", summary.to_compact_text());
        println!(
            "DONE: eval={:.2}ms total={:.2}ms",
            eval_ms,
            t_total.elapsed().as_secs_f64() * 1000.0
        );
    }
    Ok(session.scene)
}

fn cmd_inspect(args: &[String]) -> Result<(), String> {
    let blend_path = args
        .first()
        .ok_or("usage: neoblender inspect <file.blend> [--export-glb out.glb]")?;
    let mut export_glb = None;
    let mut i = 1;
    while i < args.len() {
        if args[i] == "--export-glb" && i + 1 < args.len() {
            export_glb = Some(Path::new(args[i + 1].as_str()));
            i += 2;
        } else {
            return Err(eval_argument_error(&args[i]));
        }
    }
    if !Path::new(blend_path).is_file() {
        return Err(format!(
            "inspect: input file '{blend_path}' does not exist; first export it with neoblender eval --blend"
        ));
    }
    let b = BlenderBridge::discover(None)?;
    b.ensure_running()?;
    let info = b.inspect_blend(Path::new(blend_path), export_glb)?;
    if json_mode() {
        report_field("inspection", serde_json::json!(info));
    } else {
        println!("{}", serde_json::to_string_pretty(&info).unwrap_or_default());
    }
    if let Some(p) = export_glb {
        artifact(p, "glb", serde_json::json!({}));
    }
    Ok(())
}

/// `neoblender doctor [--json] [--warm]`: what this machine renders with (GPU backend, denoisers, Blender, AgX LUT,
/// adaptive sampling defaults, CPU-only features), so an agent can check its environment in one call. `--warm`
/// compiles the GPU kernels now instead of on the first render. With `--json` the report is the `environment`
/// field of the usual `neoblender-cli-v1` document.
fn cmd_doctor(args: &[String]) -> Result<(), String> {
    let warm = args.iter().any(|a| a == "--warm");
    if let Some(path) = agx::source(args)? {
        agx::load(path)?;
    }
    let mut v = neoblender_render::diagnostics(warm);
    v["blender"] = match BlenderBridge::discover(None) {
        Ok(b) => serde_json::json!({ "found": true, "binary": b.blender_bin.to_string_lossy() }),
        Err(e) => serde_json::json!({ "found": false, "error": e }),
    };
    if json_mode() {
        report_field("environment", v);
        return Ok(());
    }
    let s = |p: &serde_json::Value| match p {
        serde_json::Value::String(t) => t.clone(),
        serde_json::Value::Null => "none".into(),
        other => other.to_string(),
    };
    println!(
        "neoblender {} ({} {})",
        s(&v["version"]),
        s(&v["platform"]["os"]),
        s(&v["platform"]["arch"])
    );
    println!(
        "path tracer : {}{}",
        match v["gpu"]["backend"].as_str() {
            Some(b) => format!("{b} on {}", s(&v["gpu"]["name"])),
            None => "CPU".into(),
        },
        v["gpu"]["warm_ms"]
            .as_f64()
            .map_or(String::new(), |ms| format!(" (kernels warmed in {:.1} s)", ms / 1e3))
    );
    println!(
        "denoisers   : GPU {}, OIDN on GPU {}, OIDN on CPU {}",
        s(&v["denoisers"]["gpu"]),
        if v["denoisers"]["oidn_gpu"] == true {
            "yes"
        } else {
            "no"
        },
        s(&v["denoisers"]["oidn_cpu"])
    );
    println!(
        "Blender     : {}",
        if v["blender"]["found"] == true {
            s(&v["blender"]["binary"])
        } else {
            s(&v["blender"]["error"])
        }
    );
    println!("AgX profile : {}", s(&v["agx_profile"]));
    println!("cache       : {}", s(&v["cache_dir"]));
    println!("adaptive    : {}", s(&v["adaptive_sampling"]["default"]));
    for n in v["notes"].as_array().into_iter().flatten() {
        println!("note        : {}", s(n));
    }
    Ok(())
}

fn cmd_blender(args: &[String]) -> Result<(), String> {
    let sub = args.first().map(|s| s.as_str()).unwrap_or("ping");
    let b = BlenderBridge::discover(None)?;
    match sub {
        "ping" => {
            b.ensure_running()?;
            let info = b.ping()?;
            if json_mode() {
                report_field("blender", serde_json::json!(info));
            } else {
                println!("{}", serde_json::to_string_pretty(&info).unwrap_or_default());
            }
        }
        "shutdown" => {
            b.shutdown()?;
            if !json_mode() {
                println!("Blender bridge daemon stopped.");
            }
        }
        other => return Err(format!("unknown blender command '{}' (use ping|shutdown)", other)),
    }
    Ok(())
}

fn print_usage() {
    let usage = format!(
        "NeoBlender (hb) {} — Agent-Native Headless 3D Modeling, Animation & PBR Engine

USAGE:
  neoblender relight <capture.exr> --out <out.png> [--gains <json>] [--look <view>] [--exposure <stops>]
  neoblender relight <capture.exr> --out <directory> --batch <edits.jsonl>
  neoblender relight <capture.exr> --out <new.exr> --exr-compression zip|none
  neoblender eval <script.nb | -> [options]
    --out <file>           Export .glb / .obj / .stl / .3mf / .usda / .blend (repeatable); a written
                           .glb/.obj/.stl/.3mf is read back and compared with the scene (READBACK lines only
                           when they differ; --json: \"readback\" on the artifact)
    --render <out.png>     CPU studio preview (--view quad|iso|cam|front|right|left|back|top)
    --bake-materials N     Bake GLB procedural maps at N x N pixels (64..2048) for other viewers
    --studio-samples N     Subpixel samples for --render and --filmstrip (1, 4 or 16, default 1)
    --filmstrip <out.png>  3x3 animation contact sheet with 3D motion trails
    --agx-lut <file.cube>  Require a local AgX Base sRGB table for display, also on relight and doctor
    --lightmix <out.exr>   Save full-frame light layers and effects. --pathtrace can share that capture
      --light-groups <json>  Map light IDs to at most eight analytic group names
      --exr-compression zip|none  Lossless 16-row ZIP or uncompressed (default)
    --lights <out.png>     Six lighting balances of a studio shot (CPU or Metal)
    --shots <out.png>      Contact sheet of studio presets
    --pathtrace <out.png>  Built-in Cycles-matched path tracer (Metal GPU or CPU) + Metal NN or OIDN denoiser
      --region x,y,w,h       Re-render only this rectangle (pixels, or fractions like 0.25,0.2,0.5,0.4) and lay it
                             into the last render (<out.png>, or --over <last.png>); same -W/-H/-s/--look/--exposure
      --revert               Put back the pixels the last --region render replaced (again: lay them in again)
      --seed N               Fixed seed, 0..4294967295 (native GPU stills and video, auto uses CPU)
      --transparent          CPU path-traced still with straight alpha. Keeps the world in reflections
      --contact-shadow <z,radius,opacity>  Add ambient contact to --transparent on a horizontal plane
      --glass-samples N      CPU total spp on glass, at least --samples (pathtrace, LightMix or traced video)
      --device auto|cpu|gpu  Path-tracer device (default auto: GPU when available; env HB_DEVICE)
    --draw <out.svg>       Dimensioned 4-view technical SVG blueprint
    --mp4 <out.mp4>        Render animation video (--mp4-pathtrace for path-traced video)
      --mp4-range START:END  Inclusive scene frames for MP4 or GIF. CPU sampling stays aligned.
      --temporal-filter      Denoise CPU video with the previous frame (zero shutter)
      --temporal-filter=centered  Use both adjacent frames (one-frame delay, CPU only)
      --no-temporal          Disable temporal processing and use independent CPU seeds
      --shutter F            Path-traced exposure in frames, 0 to 1 (default 0)
      --motion-steps N       Poses per exposure, sharing samples (default 4, CPU up to 64, GPU up to 16)
    --blend <out.blend>    Compile to 100% native .blend via persistent Blender 5.x daemon
    --cycles <out.png>     Render via persistent Blender 5.x Cycles (Metal GPU / OIDN)
    --eevee <out.png>      Render via persistent Blender 5.x EEVEE
    --width N --height N --samples N --frame F --lint --json
    --frame F              Pose for stills, bounds, lint, unpinned checks and OBJ/STL/3MF.
                           A declared expect(..., frame=...) wins. GLB and USD retain animation.
    expect(...) lines in the script print EXPECT FAIL lines and a summary (--json: \"expect\");
    --require-expect       Refuse output if checks fail or none are declared (default: report only)

  neoblender bpy <script.py> [--native-only|--blender-only] [--ir scene.json] [eval options]
  neoblender render <scene.json|capture.json> [eval options]
  neoblender three import <url|directory|index.html> --out capture.json [--fps 60 --frames N]
  neoblender three export <scene.json|capture.json|file.blend> --out viewer/
  neoblender inspect <file.blend> [--export-glb proxy.glb]
  neoblender check <scene.nb|scene.json|mesh.glb|.obj|.stl> [--profile general|game|print]
                   [--max-tris N] [--frame F] [--units mm] [--json]
                   [--device web|mobile|pc] [--device-profile my.json]
                           Export checks: flipped/inside-out, open/non-manifold, duplicates, shells;
                           game adds tri budget (100k), UVs, object scale; print adds mm size, cm3, walls;
                           --device (game) measures the .glb against a device's budgets
  neoblender measure <scene> --between A B | --ray x,y,z dx,dy,dz | --bounds A [--frame F] [--json]
                           Exact closest points / overlap / containment, first hit of a ray, world bounds
  neoblender compare <scene> --ref <picture.png|.jpg> [--view cam|front|back|left|right|top|iso]
                   [--cam ID] [--targets a,b] [--align none|fit] [--size 512] [--pass-at 0.9]
                   [--frame F] [--out compare.png] [--json]
                           Silhouette vs a reference picture's subject: overlap (IoU), edge distances,
                           the farthest gaps as 3D moves; fit (default for front/right/top) ignores framing
  neoblender fetch <https-url> --kind image|texture|hdri|model|other [--dir assets/downloads]
                   [--name NAME] [--max-mb 512] [--json]
                           Download one file safely: https, public hosts only, type checked from the
                           bytes against --kind, saved under a new plain name; never opened or run
  neoblender mcp                   Start ultra-compact 5-tool MCP server on stdio
  neoblender serve [--port 8765]   Start lightweight HTTP worker daemon
  neoblender blender ping|shutdown Manage persistent headless Blender 5.x worker
  neoblender daemon start|stop|status [--idle-timeout SECS]
                           Keep a warm render process: eval/render reuse its GPU (same output;
                           NEOBLENDER_DAEMON=0 disables, =auto starts it on demand)
  neoblender doctor [--json] [--warm]  GPU backend, denoisers, Blender, AgX LUT, CPU-only features; --warm compiles GPU kernels now
  hb skill                 Print agent DSL cheatsheet (SKILL.md)",
        env!("CARGO_PKG_VERSION")
    );
    if json_mode() {
        report_field("help", serde_json::json!(usage));
    } else {
        println!("{usage}");
    }
}

#[cfg(test)]
mod video_tests {
    use super::*;

    #[test]
    fn only_one_shot_exports_defer_layout_retention() {
        let one = |line: &str| single_output(&line.split_whitespace().map(str::to_owned).collect::<Vec<_>>());
        assert!(one("nb render scene.json --mp4 a.mp4 --out b.glb --filmstrip c.png"));
        assert!(one("nb eval scene.nb --pt still.png --device cpu"));
        assert!(one("nb eval scene.nb --pt still.png --lightmix mix.exr"));
        for many in [
            "nb mcp",
            "nb daemon start",
            "nb serve",
            "nb eval scene.nb --shots out",
            "nb render scene.json --mp4 a.mp4 --pt b.png",
            "nb bpy x.py --lights lights --pathtrace shot.png",
        ] {
            assert!(!one(many), "{many}");
        }
    }

    #[test]
    fn movie_windows_use_original_positions_and_are_inclusive() {
        let mut scene = neoblender_ir::Scene::new();
        scene.timeline.start_frame = 10;
        scene.timeline.end_frame = 13;
        assert_eq!(movie_window(&scene.timeline, None).unwrap(), 10..=13);
        assert_eq!(movie_window(&scene.timeline, Some("1:2")).unwrap(), 11..=12);
        assert_eq!(movie_window(&scene.timeline, Some("3:3")).unwrap(), 13..=13);
        for input in ["0", "3:2", "0:4", "1:1:2", "-1:2", "0:", "0:4294967296"] {
            assert!(movie_window(&scene.timeline, Some(input)).is_err());
        }
        scene.timeline.end_frame = 0;
        assert_eq!(movie_window(&scene.timeline, None).unwrap(), 10..=10);
        scene.timeline.start_frame = 0;
        scene.timeline.end_frame = u32::MAX;
        assert_eq!(
            movie_window(&scene.timeline, Some("4294967294:4294967295")).unwrap(),
            u32::MAX - 1..=u32::MAX
        );
    }

    #[test]
    fn video_requests_keep_the_explicit_spp_and_label_mixed_budgets() {
        use neoblender_render::video::VideoSampling;
        assert!(movie_sampling(Some(0)).is_err());
        assert_eq!(movie_sampling(None).unwrap().1, VideoSampling::Preview);
        for n in [1, 12, 64, 65, 128, 256, 1024] {
            assert_eq!(movie_sampling(Some(n)).unwrap(), (n, VideoSampling::Full));
        }
        let mode = VideoMode::PathTrace {
            samples: 256,
            denoise: true,
        };
        let mut st = AnimRenderStats {
            gpu_pipeline_slots: 1,
            frames_rendered: 2,
            full_spp_frames: 2,
            ..Default::default()
        };
        assert_eq!(video_details(&st, 16, 16, mode, 1.)["uniform_spp"], 256);
        st.full_spp_frames = 1;
        st.sample_reuse_frames = 1;
        let data = video_details(&st, 16, 16, mode, 1.);
        assert_eq!(data["requested_spp"], 256);
        assert_eq!(data["sample_reuse_frames"], 1);
        assert!(data["uniform_spp"].is_null());
    }

    #[test]
    fn video_timings_distinguish_command_timestamps_and_host_waits() {
        let stats = AnimRenderStats {
            frames_rendered: 10,
            gpu_pipeline_slots: 2,
            used_gpu: true,
            trace_ms: 1.5,
            trace_gpu_ms: 42.0,
            denoise_gpu_ms: 7.0,
            update_ms: 40.0,
            slot_wait_ms: 37.0,
            deferred_wait_ms: 28.0,
            moving_glass_adaptive_frames: 8,
            moving_glass_full_frames: 2,
            schedule: Some(neoblender_render::ScheduleStats {
                selected_slots: 1,
                single_frames: 7,
                dual_frames: 3,
                switches: 2,
                comparisons: 1,
                single_ms: Some(12.5),
                dual_ms: Some(13.5),
            }),
            ..Default::default()
        };
        let mode = VideoMode::PathTrace {
            samples: 24,
            denoise: true,
        };
        let details = video_details(&stats, 640, 480, mode, 55.0);
        let t = &details["timing"];
        assert_eq!(details["ms"], 55.0);
        assert_eq!(details["ms"], t["wall_ms"]);
        assert_eq!(details["trace_ms"], t["trace_call_ms"]);
        assert_eq!(t["trace_call_ms"], 1.5);
        assert_eq!(t["trace_gpu_ms"], 42.0);
        assert_eq!(t["denoise_post_gpu_ms"], 7.0);
        assert_eq!(t["geometry_update_ms"], 3.0);
        assert_eq!(t["slot_wait_ms"], 37.0);
        assert_eq!(t["deferred_wait_ms"], 28.0);
        assert_eq!(t["stages_may_overlap"], true);
        assert_eq!(details["gpu_pipeline_slots"], 2);
        assert_eq!(details["moving_glass_adaptive_frames"], 8);
        assert_eq!(details["moving_glass_full_frames"], 2);
        assert_eq!(details["schedule"]["selected_slots"], 1);
        assert_eq!(details["schedule"]["single_ms"], 12.5);
        assert_eq!(details["schedule"]["dual_frames"], 3);
        let off = video_details(&AnimRenderStats::default(), 640, 480, mode, 25.);
        assert!(off["schedule"].is_null());
    }
}

#[cfg(test)]
mod startup_crash_tests {
    #[test]
    fn startup_crash_gets_its_own_hint_and_details() {
        let e = "Blender crashed during startup (signal 11, SIGSEGV) in daemon mode, before NeoBlender could connect; \
                 not retried. This is Blender failing to start in this environment, not a socket or scene problem.\n\
                 Runtime: /Applications/Blender.app/Contents/MacOS/Blender\n\
                 Log: /tmp/nb.sock.log\n\
                 Blender crash report: /tmp/blender.crash.txt\n  # Blender 5.2.3";
        let (code, hint) = super::error_info(e);
        assert_eq!(code, "BLENDER_RUNTIME");
        assert!(
            hint.contains("did not start it again") && !hint.contains("Unix socket"),
            "{hint}"
        );
        let d = super::startup_crash_details(e).unwrap();
        assert_eq!(d["signal"], 11);
        assert_eq!(d["signal_name"], "SIGSEGV");
        assert_eq!(d["mode"], "daemon");
        assert_eq!(d["log"], "/tmp/nb.sock.log");
        assert_eq!(d["runtime"], "/Applications/Blender.app/Contents/MacOS/Blender");
        assert_eq!(d["crash_report"], "/tmp/blender.crash.txt");
        assert!(d["cause"].is_null() && d["sandbox"].is_null());
        assert!(super::startup_crash_details("Blender daemon exited early with status exit status: 0").is_none());
    }

    #[test]
    fn metal_probe_crash_in_codex_sandbox_says_what_to_do() {
        let e = "Blender crashed during startup (signal 11, SIGSEGV) in daemon mode, before NeoBlender could connect; \
                 not retried.\n\
                 Runtime: /Applications/Blender.app/Contents/MacOS/Blender\n\
                 Log: /tmp/nb.sock.log\n\
                 Sandbox: CODEX_SANDBOX=seatbelt (this command runs inside the Codex sandbox)\n\
                 Cause: Blender crashed in its Metal GPU probe (MTLBackend::metal_is_supported).\n\
                 Blender crash report: /tmp/blender.crash.txt";
        let (code, hint) = super::error_info(e);
        assert_eq!(code, "BLENDER_RUNTIME");
        assert!(hint.contains("escalated permissions") && hint.contains("5.3"), "{hint}");
        let d = super::startup_crash_details(e).unwrap();
        assert_eq!(d["cause"], "metal_gpu_probe");
        assert_eq!(d["sandbox"], "CODEX_SANDBOX=seatbelt");
    }
}
