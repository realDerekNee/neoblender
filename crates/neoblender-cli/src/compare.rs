//! `neoblender compare`: how well the scene's silhouette at one view matches the subject of a reference picture
//! (overlap, edge distances, the farthest gaps as 3D moves). The measurement is `neoblender_render::outline`;
//! its design follows angelo's outline comparison (GPL-3.0, design only, no code copied; see
//! THIRD_PARTY_NOTICES.md).

use crate::check::load_scene;
use crate::{artifact, json_mode, report_field};
use neoblender_ir::{Scene, Units};
use neoblender_kernel::evaluate_frame;
use neoblender_render::{compare_reference, decode_reference, Align, CompareOptions, StudioView};
use std::path::Path;
use std::time::Instant;

/// Parsed `compare` options shared by the CLI and MCP.
pub(crate) struct CompareAsk {
    pub view: Option<StudioView>,
    pub cam: Option<String>,
    pub opts: CompareOptions,
    pub frame: Option<f64>,
}

pub(crate) fn parse_view(s: &str) -> Result<StudioView, String> {
    Ok(match s.to_ascii_lowercase().as_str() {
        "cam" | "camera" => StudioView::Camera,
        "front" => StudioView::Front,
        "back" => StudioView::Back,
        "left" => StudioView::Left,
        "right" => StudioView::Right,
        "top" => StudioView::Top,
        "iso" => StudioView::Iso,
        other => {
            return Err(format!(
                "invalid value '{other}' for view (use cam, front, back, left, right, top or iso)"
            ))
        }
    })
}

pub(crate) fn parse_align(s: &str) -> Result<Align, String> {
    Align::parse(s).ok_or_else(|| format!("invalid value '{s}' for align (use none or fit)"))
}

/// Run one comparison on an already built scene. Returns the report's JSON, its text and the comparison picture
/// as PNG bytes.
pub(crate) fn run_compare(
    scene: &Scene,
    reference_path: &str,
    ask: &CompareAsk,
) -> Result<(serde_json::Value, String, Vec<u8>, f64), String> {
    let bytes = std::fs::read(reference_path).map_err(|e| format!("reference: {reference_path}: {e}"))?;
    let reference = decode_reference(&bytes).map_err(|e| format!("reference: {reference_path}: {e}"))?;
    let mut scene = scene.clone();
    if let Some(id) = &ask.cam {
        let i = scene.cameras.iter().position(|c| &c.id == id).ok_or_else(|| {
            let ids: Vec<&str> = scene.cameras.iter().map(|c| c.id.as_str()).collect();
            format!(
                "unknown camera '{id}' (cameras: {})",
                if ids.is_empty() {
                    "none".to_string()
                } else {
                    ids.join(", ")
                }
            )
        })?;
        let c = scene.cameras.remove(i);
        scene.cameras.insert(0, c);
    }
    let mut opts = ask.opts.clone();
    opts.view = ask.view.unwrap_or(if scene.cameras.is_empty() {
        StudioView::Front
    } else {
        StudioView::Camera
    });
    let frame = ask.frame.unwrap_or(scene.timeline.start_frame as f64);
    let ev = evaluate_frame(&scene, frame);
    let t = Instant::now();
    let (report, picture) = compare_reference(&scene, &ev, &reference, &opts).map_err(|e| {
        if e.contains("reference") && !e.contains("unknown target") {
            format!("reference: {e}")
        } else {
            e
        }
    })?;
    let ms = t.elapsed().as_secs_f64() * 1000.0;
    Ok((report.to_json(), report.to_text(), picture.encode_png(), ms))
}

fn value<'a>(args: &'a [String], i: usize, flag: &str) -> Result<&'a str, String> {
    args.get(i + 1)
        .map(|s| s.as_str())
        .ok_or_else(|| format!("{flag} requires a value"))
}

/// `neoblender compare <scene> --ref picture.png|.jpg [--view cam|front|back|left|right|top|iso] [--cam ID]
/// [--targets a,b] [--align none|fit] [--size N] [--pass-at X] [--frame F] [--units U] [--out compare.png] [--json]`
pub(crate) fn cmd_compare(args: &[String]) -> Result<(), String> {
    let mut input: Option<&str> = None;
    let mut reference: Option<&str> = None;
    let mut out: Option<&str> = None;
    let mut units: Option<Units> = None;
    let mut ask = CompareAsk {
        view: None,
        cam: None,
        opts: CompareOptions::default(),
        frame: None,
    };
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "--ref" | "--reference" => reference = Some(value(args, i, a)?),
            "--view" => ask.view = Some(parse_view(value(args, i, a)?)?),
            "--cam" => ask.cam = Some(value(args, i, a)?.to_string()),
            "--targets" => {
                ask.opts.targets = value(args, i, a)?
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect()
            }
            "--align" => ask.opts.align = Some(parse_align(value(args, i, a)?)?),
            "--size" => {
                let v = value(args, i, a)?;
                ask.opts.size = v
                    .parse()
                    .ok()
                    .filter(|n| (64..=2048).contains(n))
                    .ok_or_else(|| format!("invalid value '{v}' for --size (64 to 2048 pixels)"))?;
            }
            "--pass-at" => {
                let v = value(args, i, a)?;
                ask.opts.pass_at = v
                    .parse()
                    .ok()
                    .filter(|x: &f64| (0.0..=1.0).contains(x))
                    .ok_or_else(|| format!("invalid value '{v}' for --pass-at (0 to 1)"))?;
            }
            "--frame" | "-f" => {
                let v = value(args, i, a)?;
                ask.frame = Some(
                    v.parse()
                        .ok()
                        .filter(|f: &f64| f.is_finite())
                        .ok_or_else(|| format!("invalid value '{v}' for --frame"))?,
                );
            }
            "--units" => {
                let v = value(args, i, a)?;
                units = Some(
                    Units::from_str_loose(v)
                        .ok_or_else(|| format!("invalid value '{v}' for --units (use m, cm, mm, in, ft)"))?,
                );
            }
            "--out" | "-o" => out = Some(value(args, i, a)?),
            f if f.starts_with('-') && f != "-" => {
                return Err(format!("unknown compare option '{f}' (run neoblender compare --help)"))
            }
            p if input.is_none() => {
                input = Some(p);
                i += 1;
                continue;
            }
            other => {
                return Err(format!(
                    "unknown extra input '{other}' (usage: neoblender compare <scene> --ref picture.png)"
                ))
            }
        }
        i += 2;
    }
    let usage = "usage: neoblender compare <scene.nb|scene.json|mesh.glb|.obj|.stl> --ref <picture.png|.jpg> \
                 [--view cam|front|right|top|...] [--targets a,b] [--out compare.png]";
    let input = input.ok_or(usage)?;
    let reference = reference.ok_or_else(|| format!("--ref requires a value ({usage})"))?;
    let t = Instant::now();
    let scene = load_scene(input, units)?;
    let load_ms = t.elapsed().as_secs_f64() * 1000.0;
    let (json, text, png, compare_ms) = run_compare(&scene, reference, &ask)?;
    if let Some(path) = out {
        let p = Path::new(path);
        std::fs::write(p, &png).map_err(|e| format!("write {path}: {e}"))?;
        artifact(
            p,
            "compare_png",
            serde_json::json!({"width": json["width"], "height": json["height"]}),
        );
    }
    if json_mode() {
        report_field("compare", json);
        report_field("text", serde_json::json!(text));
        report_field("load_ms", serde_json::json!(load_ms));
        report_field("compare_ms", serde_json::json!(compare_ms));
    } else {
        println!("{text}");
        if let Some(path) = out {
            println!("EXPORT[{path}]: comparison png");
        }
        println!("DONE: load={load_ms:.2}ms compare={compare_ms:.2}ms");
    }
    Ok(())
}
