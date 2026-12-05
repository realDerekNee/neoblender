//! Unified NeoBlender CLI, MCP stdio server, and HTTP worker (`hb`).
//!
//! Subcommands:
//! - `neoblender eval <script.nb> ...`: evaluate a DSL script and export meshes, renders, `.blend`, or MP4.
//! - `neoblender inspect <file.blend>`: summarize an existing `.blend` file into compact semantic JSON.
//! - `neoblender mcp`: start the 5-tool Model Context Protocol stdio server.
//! - `neoblender serve [--port 8765]`: start the persistent HTTP worker.
//! - `neoblender blender <status|shutdown>`: manage the persistent headless Blender bridge daemon.

mod bpy;
mod http;
mod mcp;
#[cfg(feature = "portable-math")]
mod portable_math;
mod three;

use neoblender_bridge::{BlenderBridge, BlenderEngine};
use neoblender_dsl::SceneSession;
use neoblender_export::export_by_extension;
use neoblender_kernel::evaluate_frame;
use neoblender_render::{
    prepare_scene_for_blender, render_blueprint_svg, render_filmstrip, render_pathtrace_with_stats, render_studio,
    render_video_mp4_with_options, PathTraceOptions, StudioOptions, StudioView, VideoMode, VideoOptions, ViewTransform,
};
use std::io::Read;
use std::path::Path;
use std::time::Instant;

const SKILL_DOC: &str = include_str!("../../../SKILL.md");

/// CLI entry point shared by the `neoblender` binary and the legacy `hb` alias.
pub fn main() {
    if let Err(e) = run() {
        eprintln!("error: {}", e);
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        print_usage();
        return Ok(());
    }

    match args[1].as_str() {
        "eval" => cmd_eval_scene(&args[2..], None),
        "bpy" => bpy::run(&args[2..]),
        "three" => three::run(&args[2..]),
        "render" => {
            let path = args
                .get(2)
                .ok_or("usage: neoblender render scene.json [eval options]")?;
            let value: serde_json::Value =
                serde_json::from_slice(&std::fs::read(path).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
            if three::is_capture(&value) {
                three::render_capture(value, &args[3..])
            } else {
                cmd_eval_scene(
                    &args[3..],
                    Some(serde_json::from_value(value).map_err(|e| e.to_string())?),
                )
            }
        }
        "inspect" => cmd_inspect(&args[2..]),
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

fn cmd_eval_scene(args: &[String], ir: Option<neoblender_ir::Scene>) -> Result<(), String> {
    let t_total = Instant::now();
    let mut script_path: Option<String> = None;
    let mut outs: Vec<String> = Vec::new();
    let mut studio_out: Option<String> = None;
    let mut studio_view = StudioView::Quad;
    let mut filmstrip_out: Option<String> = None;
    let mut pathtrace_out: Option<String> = None;
    let mut blend_out: Option<String> = None;
    let mut cycles_out: Option<String> = None;
    let mut eevee_out: Option<String> = None;
    let mut svg_out: Option<String> = None;
    let mut mp4_out: Option<String> = None;
    let mut mp4_pathtrace = false;
    let mut shutter = 0.0f32;
    let mut motion_steps = 4u32;
    let mut no_temporal = false;
    let mut width = 800u32;
    let mut height = 600u32;
    let mut samples: Option<u32> = None; // default: PREVIEW_SPP for the path tracer, BLENDER_SPP for Cycles/EEVEE
    let mut frame: Option<f64> = None;
    let mut no_denoise = false;
    let mut look = ViewTransform::AgX;
    let mut exposure = 0.0f32;
    let mut device = neoblender_render::RenderDevice::Auto;
    let mut do_lint = false;
    let mut json_out = false;
    let mut mesh_only_glb = false;
    let mut include_cameras_glb = false;
    let mut glb_camera_specs = std::collections::BTreeMap::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out" | "-o" if i + 1 < args.len() => {
                outs.push(args[i + 1].clone());
                i += 2;
            }
            "--render" | "--studio" if i + 1 < args.len() => {
                studio_out = Some(args[i + 1].clone());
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
                    _ => StudioView::Quad,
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
            "--mp4-pathtrace" => {
                mp4_pathtrace = true;
                i += 1;
            }
            "--shutter" if i + 1 < args.len() => {
                shutter = args[i + 1].parse().unwrap_or(0.0);
                i += 2;
            }
            "--motion-steps" if i + 1 < args.len() => {
                motion_steps = args[i + 1].parse().unwrap_or(4);
                i += 2;
            }
            "--no-temporal" => {
                no_temporal = true;
                i += 1;
            }
            "--width" | "-W" if i + 1 < args.len() => {
                width = args[i + 1].parse().unwrap_or(800);
                i += 2;
            }
            "--height" | "-H" if i + 1 < args.len() => {
                height = args[i + 1].parse().unwrap_or(600);
                i += 2;
            }
            "--samples" | "-s" if i + 1 < args.len() => {
                samples = args[i + 1].parse().ok();
                i += 2;
            }
            "--frame" | "-f" if i + 1 < args.len() => {
                frame = args[i + 1].parse().ok();
                i += 2;
            }
            "--no-denoise" => {
                no_denoise = true;
                i += 1;
            }
            "--look" | "--view-transform" if i + 1 < args.len() => {
                look = ViewTransform::from_str_loose(&args[i + 1])
                    .ok_or_else(|| format!("unknown view transform '{}' (agx|standard)", args[i + 1]))?;
                i += 2;
            }
            "--exposure" if i + 1 < args.len() => {
                exposure = args[i + 1].parse().unwrap_or(0.0);
                i += 2;
            }
            "--device" if i + 1 < args.len() => {
                device = neoblender_render::RenderDevice::parse(&args[i + 1])
                    .ok_or_else(|| format!("--device expects auto|cpu|gpu, got `{}`", args[i + 1]))?;
                i += 2;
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
            "--glb-camera-specs" if i + 1 < args.len() => {
                glb_camera_specs = serde_json::from_str(&args[i + 1]).map_err(|e| format!("camera specs: {e}"))?;
                i += 2;
            }
            "--json" => {
                json_out = true;
                i += 1;
            }
            p if script_path.is_none() => {
                script_path = Some(p.to_string());
                i += 1;
            }
            other => return Err(format!("unknown eval option '{}'", other)),
        }
    }
    // Overlap Metal start-up (~17 ms) with script evaluation.
    if mp4_out.is_some() && mp4_pathtrace {
        neoblender_render::prepare_persistent();
    } else if pathtrace_out.is_some() && device != neoblender_render::RenderDevice::Cpu {
        neoblender_render::prewarm_gpu();
    }

    let t_eval = Instant::now();
    let mut session = SceneSession::new();
    let (summary, _) = if let Some(scene) = ir {
        session.scene = scene;
        session.observe_delta()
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

        session.eval_script(&src, true)?
    };
    let eval_ms = t_eval.elapsed().as_secs_f64() * 1000.0;
    let eval_frame_num = frame.unwrap_or(session.scene.timeline.start_frame as f64);

    if do_lint {
        let lint = session.lint(true);
        let ltxt = lint.to_compact_text();
        if !ltxt.is_empty() {
            println!("LINT:\n{}", ltxt);
        } else if !json_out {
            println!("LINT: CLEAN");
        }
    }

    for out_str in &outs {
        let p = Path::new(out_str);
        if p.extension().and_then(|e| e.to_str()) == Some("blend") {
            let b = BlenderBridge::discover(None)?;
            b.ensure_running()?;
            let ev = evaluate_frame(&session.scene, eval_frame_num);
            let bscene = prepare_scene_for_blender(&session.scene, &ev, width as f64 / height.max(1) as f64);
            let st = b.compile_to_blend(&bscene, p)?;
            if !json_out {
                println!(
                    "EXPORT {}: native .blend ({} objs, {:.1}ms)",
                    out_str, st.objects, st.compile_ms
                );
            }
        } else {
            let info = if mesh_only_glb && p.extension().and_then(|e| e.to_str()) == Some("glb") {
                // Blender's bpy.ops.export_scene.gltf defaults to no cameras/lights.
                // Keep them in the native IR and render, but preserve export semantics.
                let mut mesh_scene = session.scene.clone();
                mesh_scene.lights.clear();
                if !include_cameras_glb {
                    mesh_scene.cameras.clear();
                    mesh_scene.animations.retain(|track| {
                        !matches!(
                            track.channel,
                            neoblender_ir::AnimChannel::CameraPos | neoblender_ir::AnimChannel::CameraTarget
                        )
                    });
                }
                let size = neoblender_export::glb::export_glb_with_camera_specs(&mesh_scene, p, &glb_camera_specs)?;
                format!("Exported GLB ({} bytes) to {}", size, p.display())
            } else {
                export_by_extension(&session.scene, p)?
            };
            if !json_out {
                println!("EXPORT {}: {}", out_str, info);
            }
        }
    }

    if let Some(ref p) = studio_out {
        let t = Instant::now();
        let ev = evaluate_frame(&session.scene, eval_frame_num);
        let img = render_studio(
            &session.scene,
            &ev,
            &StudioOptions {
                width,
                height,
                view: studio_view,
                ..StudioOptions::default()
            },
        );
        img.save_png(Path::new(p))?;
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
        let frames = mcp::sample_timeline_frames(&session.scene, Some(9));
        let img = render_filmstrip(
            &session.scene,
            &frames,
            3,
            3,
            (width / 3).max(200),
            (height / 3).max(150),
            true,
        );
        img.save_png(Path::new(p))?;
        if !json_out {
            println!(
                "FILMSTRIP {}: 3x3 ({}x{}) in {:.2}ms",
                p,
                img.width,
                img.height,
                t.elapsed().as_secs_f64() * 1000.0
            );
        }
    }

    let pt_samples = samples.unwrap_or(neoblender_render::PREVIEW_SPP);
    let blender_samples = samples.unwrap_or(neoblender_render::BLENDER_SPP);
    if let Some(ref p) = pathtrace_out {
        let samples = pt_samples;
        let t = Instant::now();
        let ev = evaluate_frame(&session.scene, eval_frame_num);
        let (img, st) = render_pathtrace_with_stats(
            &session.scene,
            &ev,
            &PathTraceOptions {
                width,
                height,
                samples,
                denoise: !no_denoise,
                view: look,
                exposure,
                device,
                ..PathTraceOptions::default()
            },
        );
        let encode_start = Instant::now();
        img.save_png(Path::new(p))?;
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

    if let Some(ref p) = svg_out {
        let t = Instant::now();
        let ev = evaluate_frame(&session.scene, eval_frame_num);
        let svg = render_blueprint_svg(&session.scene, &ev, 1200, 900);
        std::fs::write(p, svg).map_err(|e| format!("write svg: {}", e))?;
        if !json_out {
            println!("SVG {}: {:.2}ms", p, t.elapsed().as_secs_f64() * 1000.0);
        }
    }

    if let Some(ref p) = mp4_out {
        let t = Instant::now();
        let frames = mcp::sample_timeline_frames(&session.scene, None);
        let mode = if mp4_pathtrace {
            VideoMode::PathTrace {
                samples: pt_samples.min(64),
                denoise: !no_denoise,
            }
        } else {
            VideoMode::Studio
        };
        let vopts = VideoOptions {
            shutter,
            motion_steps,
            temporal_stability: !no_temporal,
        };
        let eval_fn = |f: f64| evaluate_frame(&session.scene, f);
        let st = render_video_mp4_with_options(
            &session.scene,
            &frames,
            Some(&eval_fn),
            width,
            height,
            mode,
            vopts,
            Path::new(p),
        )?;
        if !json_out {
            if mp4_pathtrace && st.frames_rendered > 0 {
                let total_possible = st.frames_rendered * st.total_tris.max(1);
                let pct = 100.0 * st.total_moved_tris as f64 / total_possible.max(1) as f64;
                println!(
                    "VIDEO {}: {} frames ({}x{}) in {:.1}ms (incremental: {:.1}% tris updated, update {:.1}ms, trace {:.1}ms, temporal {:.1}ms)",
                    p, frames.len(), width, height, t.elapsed().as_secs_f64() * 1000.0, pct, st.update_ms, st.trace_ms, st.temporal_ms
                );
            } else {
                println!(
                    "VIDEO {}: {} frames ({}x{}) in {:.1}ms",
                    p,
                    frames.len(),
                    width,
                    height,
                    t.elapsed().as_secs_f64() * 1000.0
                );
            }
        }
    }

    if blend_out.is_some() || cycles_out.is_some() || eevee_out.is_some() {
        let b = BlenderBridge::discover(None)?;
        b.ensure_running()?;
        let ev = evaluate_frame(&session.scene, eval_frame_num);
        let bscene = prepare_scene_for_blender(&session.scene, &ev, width as f64 / height.max(1) as f64);
        if let Some(ref p) = blend_out {
            let st = b.compile_to_blend(&bscene, Path::new(p))?;
            if !json_out {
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
            if !json_out {
                println!("EEVEE {}: {}x{} in {:.1}ms", p, width, height, st.render_ms);
            }
        }
    }

    if json_out {
        println!(
            "{}",
            serde_json::json!({
                "ok": true,
                "eval_ms": eval_ms,
                "total_ms": t_total.elapsed().as_secs_f64() * 1000.0,
                "summary": summary,
            })
        );
    } else {
        print!("{}", summary.to_compact_text());
        println!(
            "DONE: eval={:.2}ms total={:.2}ms",
            eval_ms,
            t_total.elapsed().as_secs_f64() * 1000.0
        );
    }
    Ok(())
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
            i += 1;
        }
    }
    let b = BlenderBridge::discover(None)?;
    b.ensure_running()?;
    let info = b.inspect_blend(Path::new(blend_path), export_glb)?;
    println!("{}", serde_json::to_string_pretty(&info).unwrap_or_default());
    Ok(())
}

fn cmd_blender(args: &[String]) -> Result<(), String> {
    let sub = args.first().map(|s| s.as_str()).unwrap_or("ping");
    let b = BlenderBridge::discover(None)?;
    match sub {
        "ping" => {
            b.ensure_running()?;
            let info = b.ping()?;
            println!("{}", serde_json::to_string_pretty(&info).unwrap_or_default());
        }
        "shutdown" => {
            b.shutdown()?;
            println!("Blender bridge daemon stopped.");
        }
        other => return Err(format!("unknown blender command '{}' (use ping|shutdown)", other)),
    }
    Ok(())
}

fn print_usage() {
    println!(
        "NeoBlender (hb) {} — Agent-Native Headless 3D Modeling, Animation & PBR Engine

USAGE:
  neoblender eval <script.nb | -> [options]
    --out <file>           Export .glb / .obj / .stl / .3mf / .usda / .blend (repeatable)
    --render <out.png>     Ultra-fast CPU studio preview (--view quad|iso|cam|front|right|top)
    --filmstrip <out.png>  3x3 animation contact sheet with 3D motion trails
    --pathtrace <out.png>  Built-in Cycles-matched path tracer (Metal GPU or CPU) + OIDN denoiser
      --device auto|cpu|gpu  Path-tracer device (default auto: GPU when available; env HB_DEVICE)
    --draw <out.svg>       Dimensioned 4-view technical SVG blueprint
    --mp4 <out.mp4>        Render animation video (--mp4-pathtrace for path-traced video)
    --blend <out.blend>    Compile to 100% native .blend via persistent Blender 5.3 daemon
    --cycles <out.png>     Render via persistent Blender 5.3 Cycles (Metal GPU / OIDN)
    --eevee <out.png>      Render via persistent Blender 5.3 EEVEE
    --width N --height N --samples N --frame F --lint --json

  neoblender bpy <script.py> [--native-only|--blender-only] [--ir scene.json] [eval options]
  neoblender render <scene.json|capture.json> [eval options]
  neoblender three import <url|directory|index.html> --out capture.json [--fps 60 --frames N]
  neoblender three export <scene.json|capture.json|file.blend> --out viewer/
  neoblender inspect <file.blend> [--export-glb proxy.glb]
  neoblender mcp                   Start ultra-compact 5-tool MCP server on stdio
  neoblender serve [--port 8765]   Start lightweight HTTP worker daemon
  neoblender blender ping|shutdown Manage persistent headless Blender 5.3 worker
  hb skill                 Print agent DSL cheatsheet (SKILL.md)",
        env!("CARGO_PKG_VERSION")
    );
}
