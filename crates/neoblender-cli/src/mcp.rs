mod lightmix;

use base64::Engine;
use neoblender_bridge::{BlenderBridge, BlenderEngine};
use neoblender_dsl::EditorSession;
use neoblender_kernel::evaluate_frame;
use neoblender_render::{
    prepare_scene_for_blender, render_blueprint_svg, render_studio, render_studio_sampled, render_timeline_filmstrip,
    PathTraceOptions, StudioOptions, StudioView,
};

/// Width / height of MCP's previews and renders when the call gives no size (512 x 512): what lint frames for.
const MCP_PICTURE_ASPECT: f64 = 1.0;

/// Scene as handed to Blender: cameras resolved and world baked so Cycles matches the path tracer.
fn blender_scene(scene: &neoblender_ir::Scene, frame: f64, aspect: f64) -> neoblender_ir::Scene {
    let ev = evaluate_frame(scene, frame);
    prepare_scene_for_blender(scene, &ev, aspect)
}
use serde_json::{json, Value};
use std::io::{self, BufRead, Write};
use std::path::Path;
use std::time::Instant;

const SKILL_DOC: &str = include_str!("../../../SKILL.md");

pub fn run_mcp_stdio() -> Result<(), String> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = stdout.lock();
    let mut session = EditorSession::new();
    let mut bridge: Option<BlenderBridge> = None;
    let mut capture = None;
    let mut live = crate::live::LiveTap::from_env();
    // A shared live view: the agent hears its link once, with its first call's answer, to pass on.
    let mut announce = live
        .as_ref()
        .and_then(|t| t.view())
        .map(|v| format!("Live view: sharing is on (NEOBLENDER_LIVE=share), so anyone with this link can watch this NeoBlender session as it is built: {v} . Give the user this link."));

    for line_res in stdin.lock().lines() {
        let line = line_res.map_err(|e| format!("stdin read: {}", e))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                let err =
                    json!({"jsonrpc":"2.0","id":null,"error":{"code":-32700,"message":format!("parse error: {}", e)}});
                let _ = writeln!(out, "{}", err);
                let _ = out.flush();
                continue;
            }
        };

        let id = req.get("id").cloned();
        let method = req.get("method").and_then(|v| v.as_str()).unwrap_or("");
        let params = req.get("params").cloned().unwrap_or(json!({}));

        // Notifications have no id -> no response required
        if id.is_none() {
            continue;
        }
        let id = id.unwrap();

        let resp = match method {
            "initialize" => {
                if let (Some(tap), Some(name)) = (
                    live.as_mut(),
                    params
                        .get("clientInfo")
                        .and_then(|c| c.get("name"))
                        .and_then(|n| n.as_str()),
                ) {
                    tap.set_source(name);
                }
                json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {
                            "tools": {},
                            "resources": {}
                        },
                        "serverInfo": {
                            "name": "neoblender",
                            "version": env!("CARGO_PKG_VERSION")
                        }
                    }
                })
            }
            "ping" => json!({"jsonrpc": "2.0", "id": id, "result": {}}),
            "resources/list" => json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "resources": [{
                        "uri": "neoblender://skill",
                        "name": "NeoBlender DSL & Workflow Guide",
                        "mimeType": "text/markdown"
                    }]
                }
            }),
            "resources/read" => json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "contents": [{
                        "uri": "neoblender://skill",
                        "mimeType": "text/markdown",
                        "text": SKILL_DOC
                    }]
                }
            }),
            "tools/list" => json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "tools": tool_schemas()
                }
            }),
            "tools/call" => {
                let name = params.get("name").and_then(|v| v.as_str()).unwrap_or("");
                let args = params.get("arguments").cloned().unwrap_or(json!({}));
                let t_call = crate::live::now_ms();
                let result = dispatch_tool(&mut session, &mut bridge, &mut capture, name, &args);
                if let Some(tap) = live.as_mut() {
                    tap.emit(live_call(name, &args, &result, t_call).as_call(), &session.scene);
                }
                match result {
                    Ok(mut content) => {
                        if let Some(note) = announce.take() {
                            content.push(json!({ "type": "text", "text": note }));
                        }
                        json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": { "content": content }
                        })
                    }
                    Err(msg) => json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "isError": true,
                            "content": [{ "type": "text", "text": msg }]
                        }
                    }),
                }
            }
            _ => json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": { "code": -32601, "message": format!("method not found: {}", method) }
            }),
        };

        writeln!(out, "{}", resp).map_err(|e| format!("stdout write: {}", e))?;
        out.flush().map_err(|e| format!("stdout flush: {}", e))?;
    }
    Ok(())
}

/// What the live tap shows of one MCP call: its first text and the preview image it returned, if any.
struct LiveCall<'a> {
    name: &'a str,
    args: &'a Value,
    ok: bool,
    text: String,
    image: Option<Vec<u8>>,
    t_call: f64,
}

impl LiveCall<'_> {
    fn as_call(&self) -> crate::live::Call<'_> {
        crate::live::Call {
            iface: "mcp",
            tool: self.name,
            args: self.args,
            ok: self.ok,
            text: &self.text,
            t_call: self.t_call,
            image: self.image.as_deref(),
        }
    }
}

fn live_call<'a>(name: &'a str, args: &'a Value, result: &Result<Vec<Value>, String>, t_call: f64) -> LiveCall<'a> {
    let (ok, text, image) = match result {
        Ok(content) => {
            let text = content
                .iter()
                .find_map(|c| c.get("text").and_then(|t| t.as_str()))
                .unwrap_or("")
                .to_string();
            let image = content
                .iter()
                .find_map(|c| c.get("data").and_then(|d| d.as_str()))
                .and_then(|b| base64::engine::general_purpose::STANDARD.decode(b).ok());
            // A render saved to a file (`out`) shows nothing inline: watchers get the still from the file.
            let image = image.or_else(|| (name == "nb_render").then(|| crate::live::photo_file(args)).flatten());
            (true, text, image)
        }
        Err(e) => (false, e.clone(), None),
    };
    LiveCall {
        name,
        args,
        ok,
        text,
        image,
        t_call,
    }
}

/// Five tools, about 1,200 schema tokens.
pub fn tool_schemas() -> Value {
    json!([
        {
            "name": "nb_eval",
            "description": "Apply DSL, lint, check expect(), preview and export. Script errors roll back.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "code": { "type": "string" },
                    "reset": { "type": "boolean", "default": false, "description": "Clear first" },
                    "frame": { "type": "number", "description": "Pose for preview, bounds, lint, unpinned checks, OBJ/STL/3MF" },
                    "require_expect": { "type": "boolean", "description": "Roll back on missing or failed expect()" },
                    "lint": { "type": "boolean", "description": "Geometry, framing, motion (default on)" },
                    "preview": { "type": "string", "enum": ["quad", "iso", "cam", "front", "right", "left", "back", "top", "filmstrip"], "description": "Inline PNG. Quad = front/right/top/cam" },
                    "wireframe": { "type": "boolean" },
                    "studio_samples": { "type": "integer", "enum": [1, 4, 16], "description": "Studio spp (default 1)" },
                    "bake_materials": { "type": "integer", "minimum": 64, "maximum": 2048, "description": "GLB texture size in pixels" },
                    "out": { "type": "array", "items": { "type": "string" }, "description": "GLB/OBJ/STL/3MF (verified), blend/usda/svg/mp4" }
                },
                "required": ["code"]
            }
        },
        {
            "name": "nb_observe",
            "description": "Inspect parts, lint and check exports or expectations. Measure bounds (a), gap/overlap (a,b) or ray hits. Compare silhouettes (IoU and fixes).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "mode": { "type": "string", "enum": ["delta", "full", "part", "lint", "check", "measure", "compare", "expect"], "default": "delta" },
                    "part": { "type": "string", "description": "Object ID" },
                    "frame": { "type": "number" },
                    "profile": { "type": "string", "enum": ["general", "game", "print"] },
                    "device": { "type": "string", "description": "web|mobile|pc|<file>.json budgets" },
                    "a": { "type": "string" },
                    "b": { "type": "string" },
                    "ray_origin": { "type": "array" },
                    "ray_dir": { "type": "array" },
                    "reference": { "type": "string", "description": "PNG/JPEG path (cut-out or plain background)" },
                    "view": { "type": "string", "enum": ["cam", "front", "back", "left", "right", "top", "iso"] },
                    "targets": { "type": "array" },
                    "align": { "type": "string", "enum": ["none", "fit"] }
                }
            }
        },
        {
            "name": "nb_render",
            "description": "Render views or video. Relight edits a capture.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "mode": { "type": "string", "enum": ["quad", "iso", "cam", "front", "right", "left", "back", "top", "filmstrip", "pathtrace", "shots", "relight", "cycles", "eevee", "mp4", "svg"] },
                    "gains": { "type": "object", "description": "Per-group nonnegative gain or [r,g,b] (default 1, 0 off)" },
                    "aliases": { "type": "object", "additionalProperties": { "type": "string" }, "description": "Map light IDs to 8 groups max, plus world and emissive" },
                    "device": { "type": "string", "enum": ["auto", "cpu", "gpu"] },
                    "look": { "type": "string", "description": "View transform, e.g. agx" },
                    "exposure": { "type": "number", "description": "Stops for pathtrace/relight" },
                    "quality": { "type": "string", "enum": ["draft", "preview", "final"] },
                    "wireframe": { "type": "boolean" },
                    "studio_samples": { "type": "integer", "enum": [1, 4, 16], "description": "Studio spp (default 1)" },
                    "out": { "type": "string", "description": "Path, else inline PNG" },
                    "width": { "type": "integer" },
                    "height": { "type": "integer" },
                    "samples": { "type": "integer", "description": "12 pathtrace/relight, 32 Cycles/EEVEE" },
                    "seed": { "type": "integer", "minimum": 0, "maximum": 4294967295u64, "description": "Repeatable CPU sample pattern for pathtrace or relight" },
                    "glass_samples": { "type": "integer", "minimum": 1, "description": "Total CPU samples on directly visible glass in pathtrace or relight, at least samples" },
                    "frame": { "type": "number" },
                    "denoise": { "type": "boolean" },
                    "transparent": { "type": "boolean", "description": "CPU pathtrace RGBA, including region edits" },
                    "contact_shadow": {
                        "type": "object", "description": "Ambient contact under a transparent still. World XY plane.",
                        "properties": {
                            "z": {"type":"number"},
                            "radius": {"type":"number","exclusiveMinimum":0},
                            "opacity": {"type":"number","minimum":0,"maximum":1}
                        },
                        "required":["z","radius","opacity"],"additionalProperties":false
                    },
                    "region": { "type": "array", "description": "Pathtrace [x,y,w,h] into existing out" }
                },
                "required": ["mode"]
            }
        },
        {
            "name": "nb_blend",
            "description": "Inspect .blend, compile a fresh file or run unrestricted bpy in background Blender.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": { "type": "string", "enum": ["inspect", "compile", "exec", "ping"] },
                    "path": { "type": "string", "description": ".blend path" },
                    "code": { "type": "string", "description": "bpy snippet for action=exec" },
                    "export_glb": { "type": "string", "description": "Inspect proxy path (.glb)" }
                },
                "required": ["action"]
            }
        },
        {
            "name": "nb_tx",
            "description": "Save, restore, list or drop snapshots, or reset.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": { "type": "string", "enum": ["snapshot", "rollback", "list", "drop", "reset"] },
                    "name": { "type": "string" }
                },
                "required": ["action"]
            }
        }
    ])
}

fn ensure_bridge<'a>(slot: &'a mut Option<BlenderBridge>) -> Result<&'a BlenderBridge, String> {
    if slot.is_none() {
        let b = BlenderBridge::discover(None)?;
        b.ensure_running()?;
        *slot = Some(b);
    }
    Ok(slot.as_ref().unwrap())
}

fn dispatch_tool(
    session: &mut EditorSession,
    bridge: &mut Option<BlenderBridge>,
    capture: &mut Option<lightmix::Capture>,
    name: &str,
    args: &Value,
) -> Result<Vec<Value>, String> {
    match name {
        "nb_eval" | "hb_eval" => {
            let t0 = Instant::now();
            let do_lint = crate::requests::flag(args, "lint", true)?;
            let preview = args
                .get("preview")
                .or_else(|| args.get("render"))
                .map(|v| v.as_str().ok_or("preview must be a string"))
                .transpose()?;
            if let Some(mode) = preview {
                preview_view(mode)?;
            }
            let wire = crate::requests::flag(args, "wireframe", false)?;
            let studio_samples = crate::requests::studio_samples(args, preview.is_some())?;
            let bake_materials = crate::requests::number(args, "bake_materials")?;
            if let Some(side) = bake_materials {
                neoblender_render::bake::validate_size(side).map_err(|e| format!("bake_materials: {e}"))?;
                if !args.get("out").and_then(Value::as_array).is_some_and(|paths| {
                    paths
                        .iter()
                        .filter_map(Value::as_str)
                        .any(|p| crate::readback::Format::of(Path::new(p)) == Some(crate::readback::Format::Glb))
                }) {
                    return Err("bake_materials requires a GLB in out".into());
                }
            }
            session.set_shot_aspect(MCP_PICTURE_ASPECT);
            let crate::requests::Edit {
                pose,
                summary,
                diff,
                expectation,
                reset,
            } = crate::requests::evaluate(session, args, false).map_err(|e| {
                format!("{e}\nSCENE UNCHANGED: nothing from this call was applied; fix and resend the whole script.")
            })?;
            *capture = None;
            let frame = pose.as_ref().map(|e| e.frame);
            let cached = std::cell::OnceCell::new();
            let current = || {
                pose.as_ref().unwrap_or_else(|| {
                    cached.get_or_init(|| session.evaluate_frame(session.scene.timeline.start_frame as f64))
                })
            };
            let mut text = if reset {
                summary.to_compact_text()
            } else {
                diff.to_compact_text(&summary)
            };

            if !session.warnings().is_empty() {
                text.push_str("\nWARN:\n");
                for w in session.warnings() {
                    text.push_str(w);
                    text.push('\n');
                }
            }

            if do_lint {
                // Framing for MCP's own pictures (previews and renders default to 512 x 512).
                let lint = session.lint_at(current(), true, MCP_PICTURE_ASPECT);
                let ltxt = lint.feedback_text();
                if !ltxt.is_empty() {
                    text.push_str("\nLINT:\n");
                    text.push_str(&ltxt);
                    text.push('\n');
                }
            }
            // Every expect(...) declared so far: failing ones, then one totals line.
            if let Some(rep) = expectation {
                text.push_str(&rep.to_compact_text());
                text.push('\n');
            }

            if let Some(outs) = args.get("out").and_then(|v| v.as_array()) {
                for ov in outs {
                    if let Some(p_str) = ov.as_str() {
                        let p = Path::new(p_str);
                        let ext = p
                            .extension()
                            .and_then(|e| e.to_str())
                            .unwrap_or("")
                            .to_ascii_lowercase();
                        match ext.as_str() {
                            "blend" => {
                                let b = ensure_bridge(bridge)?;
                                let bs = prepare_scene_for_blender(&session.scene, current(), 4.0 / 3.0);
                                let st = b.compile_to_blend(&bs, p)?;
                                text.push_str(&format!(
                                    "EXPORT[{}]: native .blend ({} objs, {:.1}ms)\n",
                                    p_str, st.objects, st.compile_ms
                                ));
                                text.push_str(&crate::blend_notes(&st));
                            }
                            "svg" => {
                                let svg = render_blueprint_svg(&session.scene, current(), 1200, 900);
                                std::fs::write(p, svg).map_err(|e| format!("write svg: {}", e))?;
                                text.push_str(&format!("EXPORT[{}]: svg blueprint\n", p_str));
                            }
                            "png" => {
                                let img = render_studio(&session.scene, current(), &StudioOptions::default());
                                img.save_png(p)?;
                                text.push_str(&format!("EXPORT[{}]: studio quad png\n", p_str));
                            }
                            "mp4" | "gif" => {
                                let stats = neoblender_render::video::render_studio_timeline(
                                    &session.scene,
                                    crate::movie_window(&session.scene.timeline, None)?,
                                    640,
                                    360,
                                    p,
                                )?;
                                text.push_str(&format!("EXPORT[{}]: {} frames video\n", p_str, stats.frames_rendered));
                            }
                            _ => {
                                let (info, prepared) =
                                    crate::export_native(&session.scene, p, pose.as_ref(), bake_materials, 4. / 3.)?;
                                text.push_str(&format!("EXPORT[{}]: {}\n", p_str, info));
                                // .glb / .obj / .stl / .3mf read back: lines only when the file differs from the scene.
                                if let Some(rb) =
                                    crate::readback::read_back_from(&prepared, &session.scene, p, pose.as_ref())
                                {
                                    for line in rb.lines(p_str) {
                                        text.push_str(&line);
                                        text.push('\n');
                                    }
                                }
                            }
                        }
                    }
                }
            }

            text.push_str(&format!("EVAL_MS: {:.2}", t0.elapsed().as_secs_f64() * 1000.0));
            let mut content = vec![json!({ "type": "text", "text": text })];

            // `render` was the documented name in older SKILL.md text; accept both.
            if let Some(prev) = preview {
                let png = render_preview_sampled(&session.scene, prev, 512, 512, frame, wire, studio_samples)?;
                let b64 = base64::engine::general_purpose::STANDARD.encode(png);
                content.push(json!({ "type": "image", "data": b64, "mimeType": "image/png" }));
            }
            Ok(content)
        }

        "nb_observe" | "hb_observe" => {
            let frame = crate::requests::frame(args)?;
            let mode = match args.get("mode") {
                Some(v) => v.as_str().ok_or("observe mode must be a string")?,
                None => "delta",
            };
            if mode == "compare" {
                let reference = args
                    .get("reference")
                    .and_then(|v| v.as_str())
                    .ok_or("mode=compare requires 'reference' (a PNG or JPEG path)")?;
                let targets: Vec<String> = match args.get("targets") {
                    Some(serde_json::Value::Array(xs)) => {
                        xs.iter().filter_map(|x| x.as_str().map(str::to_string)).collect()
                    }
                    Some(serde_json::Value::String(t)) => t.split(',').map(|x| x.trim().to_string()).collect(),
                    _ => Vec::new(),
                };
                let mut opts = neoblender_render::CompareOptions {
                    targets,
                    ..Default::default()
                };
                if let Some(a) = args.get("align").and_then(|v| v.as_str()) {
                    opts.align = Some(crate::compare::parse_align(a)?);
                }
                if let Some(p) = args.get("pass_at").and_then(|v| v.as_f64()) {
                    opts.pass_at = p;
                }
                if let Some(n) = args.get("size").and_then(|v| v.as_u64()) {
                    opts.size = n.clamp(64, 2048) as u32;
                }
                let ask = crate::compare::CompareAsk {
                    view: args
                        .get("view")
                        .and_then(|v| v.as_str())
                        .map(crate::compare::parse_view)
                        .transpose()?,
                    cam: args.get("cam").and_then(|v| v.as_str()).map(str::to_string),
                    opts,
                    frame,
                };
                let (_, text, png, _) = crate::compare::run_compare(&session.scene, reference, &ask)?;
                return Ok(vec![
                    json!({ "type": "text", "text": text }),
                    json!({ "type": "image", "data": base64::engine::general_purpose::STANDARD.encode(&png), "mimeType": "image/png" }),
                ]);
            }
            let text = match mode {
                "full" => {
                    let mut s = session.summary();
                    if let Some(f) = frame {
                        s.set_frame_bounds(&session.evaluate_frame(f));
                    }
                    s.to_compact_text()
                }
                "lint" => {
                    let ev = session.evaluate_frame(frame.unwrap_or(session.scene.timeline.start_frame as f64));
                    let lint = session.lint_at(&ev, true, MCP_PICTURE_ASPECT);
                    let t = lint.feedback_text();
                    if t.is_empty() {
                        "LINT: CLEAN (0 issues)".into()
                    } else {
                        t
                    }
                }
                "part" => {
                    let pid = args
                        .get("part")
                        .and_then(|v| v.as_str())
                        .ok_or("mode=part requires 'part'")?;
                    let fr = frame.unwrap_or(session.scene.timeline.start_frame as f64);
                    let ev = session.evaluate_frame(fr);
                    let obj = session
                        .scene
                        .objects
                        .get(pid)
                        .ok_or_else(|| format!("object '{}' not found", pid))?;
                    let mesh = session.scene.meshes.get(&obj.mesh_id).ok_or("mesh missing")?;
                    let st = session.part_topology(pid, &ev).ok_or("mesh missing")?;
                    let bb = ev.object_aabb.get(pid).copied().unwrap_or_else(|| mesh.aabb());
                    let placement = if let Some((support, center)) = session.placement_support(pid) {
                        format!(" follows={support} axes={}", if center { "xyz" } else { "z" })
                    } else {
                        neoblender_kernel::floating_gap(&bb, session.scene.units)
                            .map(|g| format!(" above_ground={g:.4}"))
                            .unwrap_or_default()
                    };
                    format!(
                        "PART[{}]: mat={} tris={} verts={} wt={} nm={} genus={} vol={:.5} area={:.5} min=({:.3},{:.3},{:.3}) max=({:.3},{:.3},{:.3}) size=({:.3},{:.3},{:.3}){placement}",
                        pid, obj.material_id, st.triangles, st.vertices, st.watertight, st.non_manifold_edges, st.genus,
                        st.volume, st.surface_area, bb.min.x, bb.min.y, bb.min.z, bb.max.x, bb.max.y, bb.max.z,
                        bb.size().x, bb.size().y, bb.size().z
                    )
                }
                "expect" => match session.verify_expectations(frame) {
                    Some(rep) => rep.to_full_text(),
                    None => "EXPECT: none declared; add expect(...) lines to the script (see SKILL.md)".into(),
                },
                "check" => {
                    // `device`: a shipped profile id, or a profile .json file (its only profile).
                    let device = args.get("device").and_then(|v| v.as_str());
                    let profile = match args.get("profile").and_then(|v| v.as_str()) {
                        None if device.is_some() => neoblender_ir::CheckProfile::Game,
                        None => neoblender_ir::CheckProfile::General,
                        Some(p) => neoblender_ir::CheckProfile::parse(p)
                            .ok_or_else(|| format!("unknown profile '{p}'; use general|game|print"))?,
                    };
                    if device.is_some() && profile != neoblender_ir::CheckProfile::Game {
                        return Err("'device' budgets need profile game".into());
                    }
                    let opts = neoblender_kernel::CheckOptions {
                        profile,
                        tri_budget: None,
                        frame,
                    };
                    let mut text = neoblender_kernel::check_scene(&session.scene, &opts).to_compact_text();
                    if let Some(d) = device {
                        let (p, source) = if d.to_ascii_lowercase().ends_with(".json") {
                            crate::device::select(None, Some(Path::new(d)))?
                        } else {
                            crate::device::select(Some(d), None)?
                        };
                        let (facts, bytes) = crate::device::scene_facts(&session.scene)?;
                        text.push('\n');
                        text.push_str(&crate::device::measure(&facts, bytes, &p, &source, "scene").to_compact_text());
                    }
                    text
                }
                "measure" => {
                    let scene = &session.scene;
                    let fr = frame.unwrap_or(scene.timeline.start_frame as f64);
                    let ev = evaluate_frame(scene, fr);
                    let vec3 = |key: &str| -> Result<Option<[f64; 3]>, String> {
                        let Some(v) = args.get(key) else { return Ok(None) };
                        let xs: Vec<f64> = v.as_array().into_iter().flatten().filter_map(|x| x.as_f64()).collect();
                        <[f64; 3]>::try_from(xs)
                            .map(Some)
                            .map_err(|_| format!("'{key}' must be [x, y, z]"))
                    };
                    let (a, b) = (
                        args.get("a").and_then(|v| v.as_str()),
                        args.get("b").and_then(|v| v.as_str()),
                    );
                    let m = match (vec3("ray_origin")?, a, b) {
                        (Some(o), _, _) => {
                            let d = vec3("ray_dir")?.unwrap_or([0.0, 0.0, -1.0]);
                            neoblender_ir::Measurement::Ray(neoblender_kernel::measure_ray(scene, &ev, o, d)?)
                        }
                        (None, Some(a), Some(b)) => {
                            neoblender_ir::Measurement::Between(neoblender_kernel::measure_between(scene, &ev, a, b)?)
                        }
                        (None, Some(a), None) => {
                            neoblender_ir::Measurement::Bounds(neoblender_kernel::measure_bounds(scene, &ev, a)?)
                        }
                        _ => return Err("mode=measure needs a+b (distance/overlap), a (bounds) or ray_origin (+ray_dir, default down)".into()),
                    };
                    m.to_compact_text(scene.units)
                }
                "delta" => {
                    let (mut curr, diff) = session.observe_delta();
                    if let Some(f) = frame {
                        curr.set_frame_bounds(&session.evaluate_frame(f));
                    }
                    diff.to_compact_text(&curr)
                }
                other => return Err(format!("unknown observe mode '{other}'")),
            };
            Ok(vec![json!({ "type": "text", "text": text })])
        }

        "nb_render" | "hb_render" => {
            let t0 = Instant::now();
            let mode = args
                .get("mode")
                .map(|v| v.as_str().ok_or("mode must be a string"))
                .transpose()?
                .unwrap_or("quad");
            let studio_samples = crate::requests::studio_samples(
                args,
                args.get("studio_samples").is_none() || preview_view(mode).is_ok(),
            )?;
            let defaults = if mode == "shots" { (480, 270) } else { (512, 512) };
            let (w, h) = crate::requests::size(args, defaults)?;
            let (background, opts) = crate::requests::render_options(&session.scene, args, mode, (w, h))?;
            let PathTraceOptions {
                samples,
                glass_samples,
                seed,
                denoise,
                ..
            } = opts;
            let frame = crate::requests::frame(args)?.unwrap_or(session.scene.timeline.start_frame as f64);
            let _core = neoblender_render::studio_render_scope(&session.scene);
            neoblender_render::apply_render_settings(&session.scene);
            let mut sampling = if glass_samples > 0 {
                format!("{samples} base spp, {glass_samples} glass spp")
            } else {
                format!("{samples} spp")
            };
            if args.get("seed").is_some() {
                sampling.push_str(&format!(", seed {seed}"));
            }
            if background.is_transparent() {
                sampling.push_str(", transparent");
                if let Some(shadow) = background.contact_shadow() {
                    sampling.push_str(&format!(", contact shadow {}", json!(shadow)));
                }
            }
            let out_path = args.get("out").and_then(|v| v.as_str());

            match mode {
                "svg" => {
                    let ev = session.evaluate_frame(frame);
                    let svg = render_blueprint_svg(&session.scene, &ev, w.max(800), h.max(600));
                    if let Some(p) = out_path {
                        std::fs::write(p, &svg).map_err(|e| format!("write svg: {}", e))?;
                        Ok(vec![
                            json!({"type":"text","text":format!("SVG written to {} ({} bytes, {:.1}ms)", p, svg.len(), t0.elapsed().as_secs_f64()*1000.0)}),
                        ])
                    } else {
                        Ok(vec![json!({"type":"text","text":svg})])
                    }
                }
                "mp4" => {
                    let p = Path::new(out_path.unwrap_or("neoblender_anim.mp4"));
                    let stats = neoblender_render::video::render_studio_timeline(
                        &session.scene,
                        crate::movie_window(&session.scene.timeline, None)?,
                        w,
                        h,
                        p,
                    )?;
                    Ok(vec![
                        json!({"type":"text","text":format!("MP4 rendered to {} ({} frames, {:.1}ms)", p.display(), stats.frames_rendered, t0.elapsed().as_secs_f64()*1000.0)}),
                    ])
                }
                "cycles" | "eevee" => {
                    let b = ensure_bridge(bridge)?;
                    let eng = if mode == "cycles" {
                        BlenderEngine::Cycles
                    } else {
                        BlenderEngine::Eevee
                    };
                    let tmp_path = out_path.map(|s| s.to_string()).unwrap_or_else(|| {
                        std::env::temp_dir()
                            .join("hb_mcp_render.png")
                            .to_string_lossy()
                            .into_owned()
                    });
                    let bs = blender_scene(&session.scene, frame, w as f64 / h.max(1) as f64);
                    let st = b.render_still(Some(&bs), Path::new(&tmp_path), eng, w, h, samples, frame as u32)?;
                    let mut content = vec![
                        json!({"type":"text","text":format!("Blender {} render ({}x{}, {} spp, {:.1}ms, device={}) -> {}", mode, w, h, samples, st.render_ms, st.device, tmp_path)}),
                    ];
                    if out_path.is_none() {
                        if let Ok(bytes) = std::fs::read(&tmp_path) {
                            let b64 = base64::engine::general_purpose::STANDARD.encode(bytes);
                            content.push(json!({"type":"image","data":b64,"mimeType":"image/png"}));
                        }
                    }
                    Ok(content)
                }
                "relight" => {
                    // Light gains on the session's last light-grouped capture: one trace, then milliseconds per edit.
                    if args.get("region").is_some() {
                        return Err("relight requires a full frame".into());
                    }
                    let (img, groups, traced, ms) = lightmix::relight(capture, &session.scene, frame, &opts, args)?;
                    let capture_ms = (t0.elapsed().as_secs_f64() * 1000.0 - ms).max(0.0);
                    let png = img.encode_png();
                    let text = format!(
                        "Relit in {:.0} ms{} ({}x{}, {}). Light groups: {}. Gains multiply each group's light (0 = off); a preview of the edit — keep it with shot(..., key=) or the lights' energy.",
                        ms,
                        if traced { format!(" after a {capture_ms:.0} ms capture") } else { String::new() },
                        w, h, sampling,
                        groups.join(", ")
                    );
                    if let Some(p) = out_path {
                        std::fs::write(p, &png).map_err(|e| format!("write png: {}", e))?;
                        Ok(vec![json!({"type":"text","text":format!("{text}\nSaved to {p}")})])
                    } else {
                        let b64 = base64::engine::general_purpose::STANDARD.encode(png);
                        Ok(vec![
                            json!({"type":"text","text":text}),
                            json!({"type":"image","data":b64,"mimeType":"image/png"}),
                        ])
                    }
                }
                "shots" => {
                    let presets = crate::studio_shots::parse_presets(
                        args.get("presets").and_then(|v| v.as_str()).unwrap_or("all"),
                    )?;
                    let cols = if presets.len() > 4 { 3 } else { 2 };
                    let (cw, ch) = (w, h);
                    let (sheet, cells) = crate::studio_shots::contact_sheet(session, &presets, cw, ch, samples, cols)?;
                    let png = sheet.encode_png();
                    let ms = t0.elapsed().as_secs_f64() * 1000.0;
                    let order: Vec<String> = cells.iter().map(|c| format!("{} ({:.0} ms)", c.preset, c.ms)).collect();
                    let text = format!(
                        "Shot presets, left to right, top to bottom: {} ({}x{} each, {} spp, {:.0} ms). Pick one and add `shot(\"<preset>\", subject=...)` to the scene.",
                        order.join(", "), cw, ch, samples, ms
                    );
                    if let Some(p) = out_path {
                        std::fs::write(p, &png).map_err(|e| format!("write png: {}", e))?;
                        Ok(vec![json!({"type":"text","text":format!("{text}\nSaved to {p}")})])
                    } else {
                        let b64 = base64::engine::general_purpose::STANDARD.encode(png);
                        Ok(vec![
                            json!({"type":"text","text":text}),
                            json!({"type":"image","data":b64,"mimeType":"image/png"}),
                        ])
                    }
                }
                "pathtrace" => {
                    let ev = session.evaluate_frame(frame);
                    if let Some(r) = args.get("region") {
                        // [x, y, w, h]: re-render that part of the last render at `out` and lay it in.
                        let p = out_path.ok_or("region re-renders part of the image at 'out': give 'out'")?;
                        let v: Vec<String> = r
                            .as_array()
                            .map(|a| a.iter().map(|x| x.to_string()).collect())
                            .unwrap_or_default();
                        let region = neoblender_render::region::parse_region(&v.join(","), w, h)?;
                        let rep = neoblender_render::region::render_over_with_background(
                            &session.scene,
                            &ev,
                            &opts,
                            region,
                            Path::new(p),
                            None,
                            background,
                        )?;
                        let win = rep.window;
                        let mut text = format!(
                            "PathTrace region {},{} {}x{} of {}x{} laid into {} ({} px changed, traced {}x{}, {:.1}ms); replaced pixels kept in {}",
                            region.x, region.y, region.w, region.h, w, h, p, rep.changed, win.w, win.h,
                            t0.elapsed().as_secs_f64() * 1000.0, rep.prev.display()
                        );
                        for warning in &rep.warnings {
                            text.push_str(&format!("\nWARN: {warning}"));
                        }
                        return Ok(vec![json!({"type":"text","text":text})]);
                    }
                    let (img, st) = background.render(&session.scene, &ev, &opts)?;
                    let png = img.encode_png();
                    let ms = t0.elapsed().as_secs_f64() * 1000.0;
                    if let Some(p) = out_path {
                        std::fs::write(p, &png).map_err(|e| format!("write png: {}", e))?;
                        neoblender_render::region::remember_with_background(
                            &img,
                            &session.scene,
                            &ev,
                            &opts,
                            &st,
                            background,
                        );
                        Ok(vec![
                            json!({"type":"text","text":format!("PathTrace rendered to {} ({}x{}, {}, denoise={}, {:.1}ms)", p, w, h, sampling, denoise, ms)}),
                        ])
                    } else {
                        let b64 = base64::engine::general_purpose::STANDARD.encode(png);
                        Ok(vec![
                            json!({"type":"text","text":format!("PathTrace ({}x{}, {}, {:.1}ms)", w, h, sampling, ms)}),
                            json!({"type":"image","data":b64,"mimeType":"image/png"}),
                        ])
                    }
                }
                other => {
                    let wire = crate::requests::flag(args, "wireframe", false)?;
                    let png = render_preview_sampled(&session.scene, other, w, h, Some(frame), wire, studio_samples)?;
                    let ms = t0.elapsed().as_secs_f64() * 1000.0;
                    if let Some(p) = out_path {
                        std::fs::write(p, &png).map_err(|e| format!("write png: {}", e))?;
                        Ok(vec![
                            json!({"type":"text","text":format!("Studio '{}' rendered to {} ({:.1}ms)", other, p, ms)}),
                        ])
                    } else {
                        let b64 = base64::engine::general_purpose::STANDARD.encode(png);
                        Ok(vec![
                            json!({"type":"text","text":format!("Studio '{}' ({}x{}, {:.1}ms)", other, w, h, ms)}),
                            json!({"type":"image","data":b64,"mimeType":"image/png"}),
                        ])
                    }
                }
            }
        }

        "nb_blend" | "hb_blend" => {
            let action = args.get("action").and_then(|v| v.as_str()).unwrap_or("ping");
            let b = ensure_bridge(bridge)?;
            match action {
                "ping" => {
                    let info = b.ping()?;
                    Ok(vec![
                        json!({"type":"text","text":serde_json::to_string(&info).unwrap_or_default()}),
                    ])
                }
                "compile" => {
                    let p = args
                        .get("path")
                        .and_then(|v| v.as_str())
                        .ok_or("compile requires 'path'")?;
                    let bs = blender_scene(&session.scene, session.scene.timeline.start_frame as f64, 4.0 / 3.0);
                    let st = b.compile_to_blend(&bs, Path::new(p))?;
                    Ok(vec![
                        json!({"type":"text","text":format!("Compiled native .blend -> {} ({} objs, {} mats, {} rigs, {:.1}ms)\n{}", p, st.objects, st.materials, st.rigs, st.compile_ms, crate::blend_notes(&st))}),
                    ])
                }
                "inspect" => {
                    let p = args
                        .get("path")
                        .and_then(|v| v.as_str())
                        .ok_or("inspect requires 'path'")?;
                    let glb = args.get("export_glb").and_then(|v| v.as_str()).map(Path::new);
                    let rep = b.inspect_blend(Path::new(p), glb)?;
                    Ok(vec![
                        json!({"type":"text","text":serde_json::to_string_pretty(&rep).unwrap_or_default()}),
                    ])
                }
                "exec" => {
                    let code = args
                        .get("code")
                        .and_then(|v| v.as_str())
                        .ok_or("exec requires 'code'")?;
                    let save = args.get("path").and_then(|v| v.as_str()).map(Path::new);
                    let out = b.exec_bpy(code, save)?;
                    Ok(vec![json!({"type":"text","text":out})])
                }
                other => Err(format!("unknown hb_blend action '{}'", other)),
            }
        }

        "nb_tx" | "hb_tx" => {
            let action = args.get("action").and_then(|v| v.as_str()).unwrap_or("list");
            let sname = args.get("name").and_then(|v| v.as_str()).unwrap_or("default");
            let msg = match action {
                "snapshot" => {
                    session.snapshot(sname);
                    format!("Snapshot '{}' saved.", sname)
                }
                "drop" => {
                    let sname = args
                        .get("name")
                        .and_then(Value::as_str)
                        .ok_or("drop requires a snapshot name")?;
                    if !session.remove_snapshot(sname) {
                        return Err(format!("snapshot '{sname}' not found"));
                    }
                    format!("Snapshot '{sname}' removed.")
                }
                "rollback" => {
                    session.rollback(sname)?;
                    *capture = None;
                    format!("Rolled back to snapshot '{}'.", sname)
                }
                "reset" => {
                    session.reset();
                    *capture = None;
                    "Scene reset.".into()
                }
                _ => format!("Snapshots: {:?}", session.list_snapshots()),
            };
            Ok(vec![json!({"type":"text","text":msg})])
        }

        _ => Err(format!("unknown tool '{}'", name)),
    }
}

fn preview_view(mode: &str) -> Result<Option<StudioView>, String> {
    Ok(Some(match mode {
        "filmstrip" => return Ok(None),
        "quad" => StudioView::Quad,
        "iso" => StudioView::Iso,
        "cam" | "camera" => StudioView::Camera,
        "front" => StudioView::Front,
        "right" => StudioView::Right,
        "left" => StudioView::Left,
        "back" => StudioView::Back,
        "top" => StudioView::Top,
        other => {
            return Err(format!(
                "unknown preview '{other}'; use quad|iso|cam|front|right|left|back|top|filmstrip"
            ));
        }
    }))
}

/// Studio preview or filmstrip as PNG bytes. `frame` defaults to the timeline start; an unknown `mode` is an error
/// naming the valid ones (it used to fall back to quad silently).
pub(crate) fn render_preview_sampled(
    scene: &neoblender_ir::Scene,
    mode: &str,
    w: u32,
    h: u32,
    frame: Option<f64>,
    wireframe: bool,
    samples: neoblender_render::StudioSamples,
) -> Result<Vec<u8>, String> {
    let Some(view) = preview_view(mode)? else {
        let cell_w = (w / 3).max(160);
        let cell_h = (h / 3).max(120);
        crate::requests::check_image(cell_w * 3, cell_h * 3)?;
        let img = render_timeline_filmstrip(scene, cell_w, cell_h, samples);
        return Ok(img.encode_png());
    };
    let ev = evaluate_frame(scene, frame.unwrap_or(scene.timeline.start_frame as f64));
    let img = render_studio_sampled(
        scene,
        &ev,
        &StudioOptions {
            width: w,
            height: h,
            view,
            wireframe,
            ..StudioOptions::default()
        },
        samples,
    );
    Ok(img.encode_png())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn call(session: &mut EditorSession, name: &str, args: Value) -> Result<Vec<Value>, String> {
        dispatch_tool(session, &mut None, &mut None, name, &args)
    }

    #[test]
    fn drop_snapshot_does_not_reset_the_live_scene_or_consume_a_delta() {
        let mut session = EditorSession::new();
        call(&mut session, "nb_eval", json!({"code":"a=cube(1)"})).unwrap();
        call(&mut session, "nb_tx", json!({"action":"snapshot"})).unwrap();
        call(&mut session, "nb_tx", json!({"action":"snapshot","name":"old"})).unwrap();
        call(&mut session, "nb_eval", json!({"code":"a=cube(2)"})).unwrap();
        assert!(call(&mut session, "nb_tx", json!({"action":"drop"})).is_err());
        assert!(call(&mut session, "nb_tx", json!({"action":"drop","name":false})).is_err());
        let drop = json!({"action":"drop","name":"old"});
        call(&mut session, "nb_tx", drop.clone()).unwrap();
        assert!(call(&mut session, "nb_tx", drop).is_err());
        assert_eq!(session.list_snapshots(), ["default"]);
        assert_eq!(session.summary().objects["a"].size, [2.; 3]);
        call(&mut session, "nb_tx", json!({"action":"rollback"})).unwrap();
        call(&mut session, "nb_tx", json!({"action":"drop","name":"default"})).unwrap();
        assert!(session.list_snapshots().is_empty());
        assert_eq!(session.observe_delta().1.modified, ["a"]);
    }

    #[test]
    fn observe_part_reports_the_deformed_surface_at_the_requested_frame() {
        let mut session = EditorSession::new();
        let src = r#"
            rig("arm") {
                bone("fixed",head=(0,0,0),tail=(0,0,1))
                bone("free",head=(1,0,0),tail=(1,0,1))
            }
            body=box(1,0.1,1)|move(0.5,0,0.5)|skin("arm")
            pose("arm","free",0..10,from=(0,0,0),to=(0,80,0))
        "#;
        call(&mut session, "nb_eval", json!({"code":src})).unwrap();
        let mut area = vec![];
        for frame in [0., 10., 0.] {
            let parts = call(
                &mut session,
                "nb_observe",
                json!({"mode":"part","part":"body","frame":frame}),
            )
            .unwrap();
            let pose = evaluate_frame(&session.scene, frame);
            let lint = neoblender_kernel::analyze_frame_lint(&session.scene, &pose, false, 1.);
            let st = &lint.parts[0].stats;
            assert!(parts[0]["text"]
                .as_str()
                .unwrap()
                .contains(&format!("vol={:.5} area={:.5}", st.volume, st.surface_area)));
            area.push(st.surface_area);
        }
        assert_ne!(area[0], area[1]);
        assert_eq!(area[0], area[2]);
    }

    #[test]
    fn studio_samples_are_validated_before_changing_the_scene() {
        let mut s = EditorSession::new();
        let change = json!({"code":"item=cube(1)","preview":"cam","studio_samples":2});
        assert!(call(&mut s, "nb_eval", change).is_err());
        assert!(s.scene.objects.is_empty());
        call(&mut s, "nb_eval", json!({"code":"item=cube(1)"})).unwrap();
        for bad in [
            json!({"mode":"pathtrace","studio_samples":4}),
            json!({"mode":"cam","studio_samples":false}),
            json!({"mode":"cam","wireframe":"maybe"}),
            json!({"mode":0}),
        ] {
            assert!(call(&mut s, "nb_render", bad).is_err());
        }
        let args = json!({"mode":"iso","studio_samples":4,"width":69,"height":53,"wireframe":true});
        let reply = call(&mut s, "nb_render", args).unwrap();
        let expected = render_preview_sampled(
            &s.scene,
            "iso",
            69,
            53,
            None,
            true,
            neoblender_render::StudioSamples::Four,
        )
        .unwrap();
        assert_eq!(
            reply[1]["data"],
            base64::engine::general_purpose::STANDARD.encode(expected)
        );
    }

    #[test]
    fn transparent_pathtrace_round_trips_inline_files_and_regions() {
        let mut s = EditorSession::new();
        let model = |x: f64| {
            json!({"reset":true,"code":format!(r#"part = sphere(.59,16,8) | move({x},0,0) | mat("gold")
cam("front",pos=(0,-5,0),target=(0,0,0),lens=42)"#)})
        };
        call(&mut s, "nb_eval", model(0.)).unwrap();
        let args = json!({"mode":"pathtrace","width":96,"height":67,"samples":4,"denoise":false,
            "transparent":true,"seed":0,"look":"standard","exposure":-0.5});
        let png = |s: &mut EditorSession| {
            let reply = call(s, "nb_render", args.clone()).unwrap();
            assert!(reply[0]["text"].as_str().unwrap().contains("transparent"));
            base64::engine::general_purpose::STANDARD
                .decode(reply[1]["data"].as_str().unwrap())
                .unwrap()
        };
        let before = png(&mut s);
        let mut contact = args.clone();
        contact["contact_shadow"] = json!({"z":-0.55,"radius":0.8,"opacity":0.73});
        let response = call(&mut s, "nb_render", contact.clone()).unwrap();
        assert!(response[0]["text"].as_str().unwrap().contains("contact shadow"));
        let shaded = base64::engine::general_purpose::STANDARD
            .decode(response[1]["data"].as_str().unwrap())
            .unwrap();
        assert!(shaded != before);
        let dir = std::env::temp_dir().join(format!("nb-mcp-film-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join("plate.png");
        let mut save = args.clone();
        save["out"] = json!(path);
        contact["out"] = json!(path);
        call(&mut s, "nb_render", contact.clone()).unwrap();
        assert!(std::fs::read(&path).unwrap() == shaded);
        for opacity in [2., 1.00000001, -1e-90] {
            contact["contact_shadow"]["opacity"] = json!(opacity);
            assert!(call(&mut s, "nb_render", contact.clone()).is_err());
            assert!(std::fs::read(&path).unwrap() == shaded);
        }
        call(&mut s, "nb_render", save.clone()).unwrap();
        assert!(std::fs::read(&path).unwrap() == before);
        for edit in [
            json!({"transparent":null}),
            json!({"transparent":"false"}),
            json!({"transparent":0}),
            json!({"mode":"cam"}),
            json!({"mode":"relight"}),
            json!({"mode":"svg"}),
            json!({"device":"gpu"}),
        ] {
            let mut bad = save.clone();
            bad.as_object_mut().unwrap().extend(edit.as_object().unwrap().clone());
            let err = call(&mut s, "nb_render", bad).unwrap_err();
            assert!(err.contains("transparent"), "{err}");
            assert!(std::fs::read(&path).unwrap() == before);
        }
        call(&mut s, "nb_eval", model(0.27)).unwrap();
        save["region"] = json!([14, 6, 70, 55]);
        call(&mut s, "nb_render", save).unwrap();
        let updated = std::fs::read(&path).unwrap();
        assert!(before != updated);
        assert!(updated == png(&mut s));
        assert!(neoblender_render::region::prev_path(&path).exists());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn relight_reuses_only_the_current_capture_and_validates_edits_before_tracing() {
        let mut s = EditorSession::new();
        let mut capture = None;
        let mut request = |name: &str, arg: Value| dispatch_tool(&mut s, &mut None, &mut capture, name, &arg);
        let code = "item = cube(1)\nlight_area(\"key\",pos=(2,-2,3),target=(0,0,0),size=(1,1),energy=10)";
        request("nb_eval", json!({"code": code, "reset":true})).unwrap();
        let render = |edit: Value| {
            let mut v = json!({"mode":"relight","width":37,"height":23,"samples":2,"device":"cpu","denoise":false});
            v.as_object_mut().unwrap().extend(edit.as_object().unwrap().clone());
            v
        };
        let traced = |v: &[Value]| v[0]["text"].as_str().unwrap().contains(" capture");
        for bad in [
            json!({"seed":0,"mode":"cam"}),
            json!({"seed":null}),
            json!({"seed":42,"device":"gpu"}),
            json!({"seed":-1}),
            json!({"seed":"7"}),
            json!({"seed":0.5}),
            json!({"seed":4294967296u64}),
            json!({"glass_samples":0}),
            json!({"glass_samples":1}),
            json!({"glass_samples":3,"device":"gpu"}),
            json!({"glass_samples":3,"mode":"cam"}),
            json!({"gains":null}),
            json!({"gains":{"key":[1,false,0.3]}}),
            json!({"gains":{"absent":1}}),
            json!({"aliases":{"key":"emissive"}}),
            json!({"aliases":{"key":1}}),
            json!({"gains":{"key":-1}}),
            json!({"exposure":"1"}),
            json!({"frame":null}),
            json!({"device":"x"}),
            json!({"look":"bad"}),
            json!({"region":[0,0,2,1]}),
        ] {
            assert!(request("nb_render", render(bad)).is_err());
        }
        let direct = request("nb_render", render(json!({"mode":"pathtrace","seed":0}))).unwrap();
        assert!(direct[0]["text"].as_str().unwrap().contains("seed 0"));
        let locked = request("nb_render", render(json!({"seed":0}))).unwrap();
        assert!(traced(&locked));
        assert_eq!(locked[1]["data"], direct[1]["data"]);
        let first = request("nb_render", render(json!({}))).unwrap();
        assert_ne!(first[1]["data"], locked[1]["data"]);
        assert!(traced(&first));
        let edit = request(
            "nb_render",
            render(json!({"gains":{"key":0},"look":"standard","exposure":-2})),
        )
        .unwrap();
        assert!(!traced(&edit));
        assert_ne!(first[1]["data"], edit[1]["data"]);
        assert!(request("nb_eval", json!({"code":"bad = no_such_part()"})).is_err());
        let back = request("nb_render", render(json!({}))).unwrap();
        assert!(!traced(&back));
        assert_eq!(first[1]["data"], back[1]["data"]);
        for options in [
            json!({"seed":0}),
            json!({"seed":u32::MAX}),
            json!({"glass_samples":4}),
            json!({"glass_samples":8}),
            json!({"denoise":true}),
            json!({"aliases":{"key":"studio"},"gains":{"studio":0.5}}),
            json!({"samples":3}),
            json!({"frame":2}),
            json!({}),
        ] {
            assert!(traced(&request("nb_render", render(options.clone())).unwrap()));
            assert!(!traced(&request("nb_render", render(options)).unwrap()));
        }
        request("nb_tx", json!({"action":"snapshot"})).unwrap();
        request("nb_eval", json!({"code":"item = item | move(0,0,1)"})).unwrap();
        assert!(traced(&request("nb_render", render(json!({}))).unwrap()));
        request("nb_tx", json!({"action":"rollback"})).unwrap();
        let restored = request("nb_render", render(json!({}))).unwrap();
        assert!(traced(&restored));
        assert_eq!(first[1]["data"], restored[1]["data"]);
        request("nb_tx", json!({"action":"reset"})).unwrap();
        assert!(traced(&request("nb_render", render(json!({}))).unwrap()));
    }

    #[test]
    fn observe_compares_with_a_reference_picture() {
        let dir = std::env::temp_dir().join(format!("nb-mcp-compare-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let png = dir.join("ref.png");
        let mut img = neoblender_render::ImageBuffer::new(200, 200, [0, 0, 0, 0]);
        for y in 40..160 {
            for x in 70..130 {
                img.set_pixel(x, y, [90, 90, 90, 255]);
            }
        }
        img.save_png(&png).unwrap();
        let mut s = EditorSession::new();
        call(
            &mut s,
            "nb_eval",
            json!({"code": "a = box(1, 1, 2) | ground()", "reset": true}),
        )
        .unwrap();
        let out = call(
            &mut s,
            "nb_observe",
            json!({"mode": "compare", "reference": png.to_str().unwrap(), "view": "front"}),
        )
        .unwrap();
        let t = out[0]["text"].as_str().unwrap();
        assert!(t.starts_with("COMPARE front") && t.contains("cut-out"), "{t}");
        assert!(t.contains("PASS"), "{t}");
        assert_eq!(out[1]["type"], "image");
        assert!(call(&mut s, "nb_observe", json!({"mode": "compare"}))
            .unwrap_err()
            .contains("requires 'reference'"));
        assert!(call(
            &mut s,
            "nb_observe",
            json!({"mode": "compare", "reference": png.to_str().unwrap(), "view": "side"})
        )
        .is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn portable_maps_are_export_only_and_invalid_sizes_precede_edits() {
        let mut s = EditorSession::new();
        let p = std::env::temp_dir().join(format!("nb-mcp-bake-{}.glb", std::process::id()));
        for n in [json!(63), json!(8192), json!(125.5), json!("128")] {
            let error = call(
                &mut s,
                "nb_eval",
                json!({"code":"x=cube(1)","out":[p],"bake_materials":n}),
            )
            .unwrap_err();
            assert!(error.contains("bake_materials"), "{error}");
            assert!(s.scene.objects.is_empty());
        }
        let result = call(
            &mut s,
            "nb_eval",
            json!({"code":r#"a=cube(1)|mat("wood",tex="wood")"#,"out":[p],"bake_materials":128}),
        )
        .unwrap();
        assert!(!result[0]["text"].as_str().unwrap().contains("READBACK["));
        let bytes = std::fs::read(&p).unwrap();
        let gltf = neoblender_export::gltf_import::gltf_facts(&bytes, None).unwrap();
        assert_eq!(gltf.images.len(), 3);
        assert!(s.scene.image_maps().next().is_none());
        assert!(matches!(
            s.scene.materials[&s.scene.objects["a"].material_id].procedural,
            neoblender_ir::ProceduralTex::WoodGrain { .. }
        ));
        std::fs::remove_file(p).unwrap();
    }

    #[test]
    fn eval_reads_exports_back_and_check_measures_device_budgets() {
        let dir = std::env::temp_dir().join(format!("nb-mcp-readback-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (glb, obj) = (dir.join("a.glb"), dir.join("a.obj"));
        let mut s = EditorSession::new();
        let code = "a = box(1, 1, 1) | mat(\"gold\")\nanim(a, 10..40, from_pos=(3, 0, 0), to_pos=(3, 2, 0))";
        let out = call(
            &mut s,
            "nb_eval",
            json!({"code": code, "reset": true, "out": [glb.to_str().unwrap(), obj.to_str().unwrap()]}),
        )
        .unwrap();
        let t = out[0]["text"].as_str().unwrap();
        // The .glb holds the frame-start pose (clean, silent); the .obj its rest transform (one line).
        let lines: Vec<&str> = t.lines().filter(|l| l.starts_with("READBACK[")).collect();
        assert_eq!(lines.len(), 1, "{t}");
        assert!(
            lines[0].starts_with(&format!(
                "READBACK[{}]: 1 animated object is at its rest transform",
                obj.to_str().unwrap()
            )),
            "{t}"
        );
        // A paused GLB must match the same start pose and both baked IK keys.
        let rig = "rig(\"arm\") {\n bone(\"base\", head=(0,0,0), tail=(0,0,0.4))\n bone(\"upper\", parent=\"base\", \
                   tail=(0,0.05,1.2))\n bone(\"fore\", parent=\"upper\", tail=(0,0.7,1.2))\n}\n\
                   up = capsule(0.08, 0.8) | move(0,0,0.8) | attach(\"arm.upper\")\n\
                   fore = box(0.1, 0.7, 0.1) | move(0,0.35,1.2) | attach(\"arm.fore\")\n\
                   ik(\"arm\", tip=\"fore\", to=(0.4,0.5,0.6), chain=2)";
        let out = call(
            &mut s,
            "nb_eval",
            json!({"code": rig, "reset": true, "out": [glb.to_str().unwrap()]}),
        )
        .unwrap();
        let t = out[0]["text"].as_str().unwrap();
        assert!(!t.lines().any(|l| l.starts_with("READBACK[")), "{t}");
        let baked = neoblender_kernel::try_scene_for_glb(&s.scene).unwrap();
        let rb = crate::readback::read_back_from(&baked, &s.scene, &glb, None).unwrap();
        assert!(rb.clean, "{rb:?}");
        assert_eq!(rb.animation.unwrap().checked_keys, 2);
        drop(baked);
        call(&mut s, "nb_eval", json!({"code": code, "reset": true})).unwrap();

        let out = call(&mut s, "nb_observe", json!({"mode": "check", "device": "web"})).unwrap();
        let t = out[0]["text"].as_str().unwrap();
        assert!(t.starts_with("CHECK game: "), "{t}");
        assert!(
            t.lines()
                .last()
                .unwrap()
                .starts_with("DEVICE web: PASS (8 budgets; triangles 12/500000"),
            "{t}"
        );
        let team = dir.join("vr.json");
        std::fs::write(
            &team,
            r#"{"id": "vr", "name": "VR", "texture_formats": {"color": "astc_8x8", "normal": "astc_4x4", "data": "astc_8x8"}, "budgets": {"triangles": 6}}"#,
        )
        .unwrap();
        let out = call(
            &mut s,
            "nb_observe",
            json!({"mode": "check", "device": team.to_str().unwrap()}),
        )
        .unwrap();
        assert!(out[0]["text"]
            .as_str()
            .unwrap()
            .contains("DEVICE[vr] triangles: 12 over the budget of 6 (2.00x)"));
        for bad in [
            json!({"mode": "check", "device": "fridge"}),
            json!({"mode": "check", "device": "web", "profile": "print"}),
        ] {
            assert!(call(&mut s, "nb_observe", bad).is_err());
        }
        let schema = tool_schemas();
        assert_eq!(schema[1]["inputSchema"]["properties"]["device"]["type"], "string");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn selected_eval_pose_matches_observation_preview_and_static_output() {
        let mut s = EditorSession::new();
        let input = include_str!("../tests/fixtures/hinge.nb");
        let dir = std::env::temp_dir().join(format!("nb-mcp-frame-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let out = dir.join("part.stl");
        let print = dir.join("part.3mf");
        let args = json!({"code":input,"frame":10,"require_expect":true,"preview":"cam","out":[out,print]});
        let result = call(&mut s, "nb_eval", args).unwrap();
        assert!(result[0]["text"].as_str().unwrap().contains("all 3 passed"));
        assert!(!result[0]["text"].as_str().unwrap().contains("READBACK"));
        let ev = neoblender_kernel::evaluate_frame(&s.scene, 10.);
        assert_eq!(
            neoblender_export::threemf::verify_3mf_at(&s.scene, Some(&ev), &print)
                .unwrap()
                .objects,
            2
        );
        assert!(neoblender_export::threemf::verify_3mf_at(&s.scene, None, &print).is_err());
        let mesh = neoblender_export::import_mesh(&out).unwrap();
        assert!((mesh.aabb().min.x - 0.9).abs() < 1e-5);
        let still = call(&mut s, "nb_render", json!({"mode":"cam","frame":10})).unwrap();
        assert_eq!(result.last().unwrap()["data"], still.last().unwrap()["data"]);
        for invalid in [
            json!({"frame":"10"}),
            json!({"frame":null}),
            json!({"preview":"typo"}),
            json!({"wireframe":5}),
        ] {
            let mut bad = invalid;
            bad["code"] = json!("discard=cube(1)");
            bad["reset"] = json!(true);
            assert!(call(&mut s, "nb_eval", bad).is_err());
            assert!(s.scene.objects.contains_key("pin") && !s.scene.objects.contains_key("discard"));
        }
        assert!(call(&mut s, "nb_observe", json!({"mode":"measure","frame":"ten","a":"pin"})).is_err());
        let held = std::fs::read(&out).unwrap();
        let bad = json!({"code":"other=cube(1)","require_expect":true,"frame":0,"out":[out]});
        assert!(call(&mut s, "nb_eval", bad).unwrap_err().contains("EXPECT"));
        assert!(!s.scene.objects.contains_key("other"));
        assert_eq!(std::fs::read(&out).unwrap(), held);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn eval_previews_every_view_and_rejects_unknown_ones() {
        let mut s = EditorSession::new();
        let code = "a = box(1,0.5,0.3) | ground()";
        for view in ["quad", "iso", "front", "right", "left", "back", "top", "filmstrip"] {
            let out = call(&mut s, "nb_eval", json!({"code": code, "reset": true, "preview": view})).unwrap();
            assert_eq!(out.last().unwrap()["type"], "image", "{view}");
        }
        // Older SKILL.md text called the argument `render`.
        let out = call(
            &mut s,
            "nb_eval",
            json!({"code": code, "reset": true, "render": "quad", "wireframe": true}),
        )
        .unwrap();
        assert_eq!(out.last().unwrap()["type"], "image");
        let err = call(&mut s, "nb_render", json!({"mode": "bogus"})).unwrap_err();
        assert!(
            err.contains("quad|iso|cam|front|right|left|back|top|filmstrip"),
            "{err}"
        );
    }

    #[test]
    fn observe_check_and_measure() {
        let mut s = EditorSession::new();
        let code = "units(\"mm\")\na = box(10, 10, 10) | ground()\nb = box(10, 10, 10) | move(30, 0, 5)";
        call(&mut s, "nb_eval", json!({"code": code, "reset": true})).unwrap();
        let text = |out: Vec<Value>| out[0]["text"].as_str().unwrap().to_string();
        let t = text(call(&mut s, "nb_observe", json!({"mode": "check"})).unwrap());
        assert_eq!(t, "CHECK general: CLEAN (2 objects, 24 tris)");
        let t = text(call(&mut s, "nb_observe", json!({"mode": "check", "profile": "print"})).unwrap());
        assert!(t.contains("INFO[a, b]: 10.0 x 10.0 x 10.0 mm; 1.00 cm3"), "{t}");
        let t = text(call(&mut s, "nb_observe", json!({"mode": "measure", "a": "a", "b": "b"})).unwrap());
        assert!(t.starts_with("DIST[a <-> b]: 20.0000mm apart"), "{t}");
        let t = text(
            call(
                &mut s,
                "nb_observe",
                json!({"mode": "measure", "ray_origin": [30, 0, 50]}),
            )
            .unwrap(),
        );
        assert!(t.contains("hit b at 40.0000mm"), "{t}");
        let t = text(call(&mut s, "nb_observe", json!({"mode": "measure", "a": "b"})).unwrap());
        assert!(t.starts_with("BOUNDS[b]: min (25.0000, -5.0000, 0.0000)"), "{t}");
        assert!(call(&mut s, "nb_observe", json!({"mode": "measure"})).is_err());
        assert!(call(&mut s, "nb_observe", json!({"mode": "check", "profile": "x"})).is_err());
    }

    #[test]
    fn eval_and_observe_report_expectations() {
        let mut s = EditorSession::new();
        let text = |out: Vec<Value>| out[0]["text"].as_str().unwrap().to_string();
        // Without expect(...) the reply is what it was.
        let t = text(
            call(
                &mut s,
                "nb_eval",
                json!({"code": "a = box(1,1,1) | ground()", "reset": true}),
            )
            .unwrap(),
        );
        assert!(!t.contains("EXPECT"), "{t}");
        let t = text(call(&mut s, "nb_observe", json!({"mode": "expect"})).unwrap());
        assert!(t.starts_with("EXPECT: none declared"), "{t}");

        let code = "a = box(1,1,1) | ground()\nb = box(0.5,0.5,0.5) | on(a)\nc = box(0.5,0.5,0.5) | move(0,0,1.3)\n\
                    expect(\"touch\", b, a)\nexpect(\"touch\", c, a)";
        let t = text(call(&mut s, "nb_eval", json!({"code": code, "reset": true})).unwrap());
        assert!(
            t.contains("EXPECT FAIL[c~a] L5 touch: 50.00 mm apart (want touch within 0.10 mm)"),
            "{t}"
        );
        assert!(
            t.contains("EXPECT: 1 of 2 failed\n") && !t.contains("EXPECT ok["),
            "{t}"
        );
        // A failing expectation is not an error: the scene was applied.
        assert!(s.scene.objects.contains_key("c"));
        let t = text(call(&mut s, "nb_observe", json!({"mode": "expect"})).unwrap());
        assert!(t.starts_with("EXPECT ok[b~a] L4 touch: touching"), "{t}");
        // Declared once, re-verified after every later edit.
        let t = text(call(&mut s, "nb_eval", json!({"code": "c = c | move(0,0,-0.05)"})).unwrap());
        assert!(t.contains("EXPECT: all 2 passed"), "{t}");
        let schema = tool_schemas().to_string();
        assert!(schema.contains("\"compare\",\"expect\"]"), "{schema}");
    }

    #[test]
    fn delta_reports_global_edits_and_pending_restores_once() {
        let mut s = EditorSession::new();
        let model = "p=cube(1)\ntimeline(fps=30,frames=20)";
        call(&mut s, "nb_eval", json!({"code":model,"reset":true})).unwrap();
        call(&mut s, "nb_tx", json!({"action":"snapshot"})).unwrap();
        let change = "timeline(fps=24,frames=20)\nenv(\"dark_studio\",strength=.2)";
        let edit = call(&mut s, "nb_eval", json!({"code":change,"lint":false})).unwrap();
        let check = |response: &[Value]| {
            let text = response[0]["text"].as_str().unwrap();
            assert!(
                text.contains("animation changed") && text.contains("environment changed"),
                "{text}"
            );
        };
        check(&edit);
        call(&mut s, "nb_tx", json!({"action":"rollback"})).unwrap();
        assert!(call(&mut s, "nb_eval", json!({"code":"bad_operator()"})).is_err());
        for invalid in [json!(1), json!(null), json!("delat")] {
            assert!(call(&mut s, "nb_observe", json!({"mode":invalid})).is_err());
        }
        call(&mut s, "nb_observe", json!({"mode":"full"})).unwrap();
        check(&call(&mut s, "nb_observe", json!({"mode":"delta","frame":5})).unwrap());
        let repeated = call(&mut s, "nb_observe", json!({"mode":"delta","frame":9})).unwrap();
        assert!(!repeated[0]["text"].as_str().unwrap().contains(" changed"));
    }

    #[test]
    fn guarded_mcp_edit_rolls_back_before_any_export() {
        let mut session = EditorSession::new();
        let model = "plate = cube(1) | ground()\nknob = cube(0.2) | on(plate)\nexpect(\"touch\", knob, plate)";
        call(&mut session, "nb_eval", json!({"code":model, "require_expect":true})).unwrap();
        let path = std::env::temp_dir().join(format!("nb-guard-mcp-{}.glb", std::process::id()));
        std::fs::write(&path, b"unchanged").unwrap();
        for (code, reset) in [("base = cube(1)", true), ("knob = knob | move(0,0,0.002)", false)] {
            let err = call(
                &mut session,
                "nb_eval",
                json!({"code":code,"reset":reset,"require_expect":true,"out":[path]}),
            )
            .unwrap_err();
            assert!(err.contains("EXPECT:") && err.contains("SCENE UNCHANGED"), "{err}");
            assert_eq!(std::fs::read(&path).unwrap(), b"unchanged");
        }
        let edit = "plate = plate | scale(1,1,2)";
        call(
            &mut session,
            "nb_eval",
            json!({"code":edit,"require_expect":true,"out":[path]}),
        )
        .unwrap();
        assert_eq!(session.scene.objects["knob"].transform.translation[2], 2.0);
        let report = call(&mut session, "nb_observe", json!({"mode":"part","part":"knob"})).unwrap();
        assert!(report[0]["text"].as_str().unwrap().contains("follows=plate axes=xyz"));
        assert!(std::fs::read(&path).unwrap().starts_with(b"glTF"));
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn invalid_render_fields_and_mistyped_flags_fail_before_the_scene_changes() {
        let mut s = EditorSession::new();
        call(&mut s, "nb_eval", json!({"code":"base = cube(1)"})).unwrap();
        for arg in [
            json!({"width": -1}),
            json!({"height":0}),
            json!({"samples":4294967296u64}),
            json!({"width":65536,"height":65536}),
            json!({"denoise":"false"}),
        ] {
            assert!(call(&mut s, "nb_render", arg).is_err());
        }
        for field in ["reset", "lint", "require_expect"] {
            let mut args = json!({"code":"piece = cube(2)"});
            args[field] = json!("false");
            assert!(call(&mut s, "nb_eval", args).is_err());
            assert!(s.scene.objects.contains_key("base"));
            assert_eq!(s.scene.objects.len(), 1);
        }
    }

    #[test]
    fn failing_eval_says_the_scene_is_unchanged() {
        let mut s = EditorSession::new();
        call(&mut s, "nb_eval", json!({"code": "a = box(1,1,1)", "reset": true})).unwrap();
        let err = call(&mut s, "nb_eval", json!({"code": "b = cube(1)\nc = nosuch(1)"})).unwrap_err();
        assert!(err.contains("SCENE UNCHANGED"), "{err}");
        assert!(!s.scene.objects.contains_key("b"));
    }
}
