//! `neoblender check` (export checks: general / game / print) and `neoblender measure` (distance, overlap,
//! ray cast, bounds) on a DSL script, an IR scene `.json`, or a mesh file (`.glb` / `.obj` / `.stl`).

use crate::{json_mode, report_field};
use neoblender_dsl::SceneSession;
use neoblender_ir::{CheckProfile, Expectation, Measurement, Scene, SceneObject, Transform, Units};
use neoblender_kernel::{
    check_scene, evaluate_frame, measure_between, measure_bounds, measure_ray, verify_expectations, CheckOptions,
};
use std::io::Read;
use std::path::Path;
use std::time::Instant;

/// Loads what `check` / `measure` work on. Mesh files become one object named after the file (geometry only;
/// glTF node names and materials are not kept). `units` overrides the scene units (a mesh file has none: meters).
pub(crate) fn load_scene(path: &str, units: Option<Units>) -> Result<Scene, String> {
    load_input(path, units).map(|(scene, _)| scene)
}

/// [`load_scene`] plus the `expect(...)` declarations of a DSL script (none for other inputs).
fn load_input(path: &str, units: Option<Units>) -> Result<(Scene, Vec<Expectation>), String> {
    let mut expectations = Vec::new();
    let p = Path::new(path);
    let ext = p
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .unwrap_or_default();
    let mut scene = match ext.as_str() {
        "glb" | "gltf" | "obj" | "stl" => {
            let mesh = neoblender_export::import_mesh(p)?;
            let id = p.file_stem().and_then(|s| s.to_str()).unwrap_or("mesh").to_string();
            let mut s = Scene::new();
            s.meshes.insert(id.clone(), mesh);
            s.objects.insert(
                id.clone(),
                SceneObject {
                    id: id.clone(),
                    mesh_id: id,
                    material_id: "studio_clay".into(),
                    transform: Transform::IDENTITY,
                    parent: None,
                    rig_attach: None,
                    visible: true,
                    collection: "Scene".into(),
                    tags: Vec::new(),
                },
            );
            s
        }
        "json" => {
            let bytes = std::fs::read(p).map_err(|e| format!("read {path}: {e}"))?;
            serde_json::from_slice(&bytes).map_err(|e| format!("{path} is not a NeoBlender scene .json: {e}"))?
        }
        _ => {
            let src = if path == "-" {
                let mut s = String::new();
                std::io::stdin()
                    .read_to_string(&mut s)
                    .map_err(|e| format!("read stdin: {e}"))?;
                s
            } else {
                std::fs::read_to_string(p).map_err(|e| format!("read {path}: {e}"))?
            };
            let mut session = SceneSession::new();
            session.eval_script(&src, true).map_err(|e| format!("DSL: {e}"))?;
            expectations = session.expectations().to_vec();
            session.scene
        }
    };
    if let Some(u) = units {
        scene.units = u;
    }
    Ok((scene, expectations))
}

fn value<'a>(args: &'a [String], i: usize, flag: &str) -> Result<&'a str, String> {
    args.get(i + 1)
        .map(|s| s.as_str())
        .ok_or_else(|| format!("{flag} requires a value"))
}

fn number<T: std::str::FromStr>(s: &str, flag: &str) -> Result<T, String> {
    s.parse().map_err(|_| format!("invalid value '{s}' for {flag}"))
}

fn vec3(s: &str, flag: &str) -> Result<[f64; 3], String> {
    let v: Vec<f64> = s
        .split(',')
        .map(|x| x.trim().parse::<f64>())
        .collect::<Result<_, _>>()
        .map_err(|_| format!("invalid value '{s}' for {flag} (expects x,y,z)"))?;
    <[f64; 3]>::try_from(v).map_err(|_| format!("invalid value '{s}' for {flag} (expects x,y,z)"))
}

fn units_flag(s: &str) -> Result<Units, String> {
    Units::from_str_loose(s).ok_or_else(|| format!("invalid value '{s}' for --units (use m, cm, mm, in, ft)"))
}

/// Options shared by both commands; returns true when `args[*i]` was one of them.
fn common_option(
    args: &[String],
    i: &mut usize,
    frame: &mut Option<f64>,
    units: &mut Option<Units>,
) -> Result<bool, String> {
    match args[*i].as_str() {
        "--frame" | "-f" => {
            let f: f64 = number(value(args, *i, "--frame")?, "--frame")?;
            if !f.is_finite() {
                return Err("invalid value: --frame must be finite".into());
            }
            *frame = Some(f);
        }
        "--units" => *units = Some(units_flag(value(args, *i, "--units")?)?),
        _ => return Ok(false),
    }
    *i += 2;
    Ok(true)
}

/// `neoblender check <scene> [--profile general|game|print] [--max-tris N] [--frame F] [--units U]
/// [--device web|mobile|pc] [--device-profile file.json] [--json]`
pub(crate) fn cmd_check(args: &[String]) -> Result<(), String> {
    let mut input: Option<&str> = None;
    let mut opts = CheckOptions::default();
    let mut units = None;
    let mut profile_given = false;
    let (mut device, mut device_file): (Option<&str>, Option<&str>) = (None, None);
    let mut i = 0;
    while i < args.len() {
        if common_option(args, &mut i, &mut opts.frame, &mut units)? {
            continue;
        }
        match args[i].as_str() {
            "--profile" | "-p" => {
                let v = value(args, i, "--profile")?;
                opts.profile = CheckProfile::parse(v)
                    .ok_or_else(|| format!("invalid value '{v}' for --profile (use general, game or print)"))?;
                profile_given = true;
                i += 2;
            }
            "--device" => {
                device = Some(value(args, i, "--device")?);
                i += 2;
            }
            "--device-profile" => {
                device_file = Some(value(args, i, "--device-profile")?);
                i += 2;
            }
            "--max-tris" => {
                opts.tri_budget = Some(number(value(args, i, "--max-tris")?, "--max-tris")?);
                i += 2;
            }
            f if f.starts_with('-') && f != "-" => {
                return Err(format!("unknown check option '{f}' (run neoblender check --help)"))
            }
            p if input.is_none() => {
                input = Some(p);
                i += 1;
            }
            other => {
                return Err(format!(
                    "unknown extra input '{other}' (usage: neoblender check <scene> [options])"
                ))
            }
        }
    }
    let input = input
        .ok_or("usage: neoblender check <scene.nb|scene.json|mesh.glb|.obj|.stl> [--profile general|game|print]")?;
    // Device budgets belong to the game profile (implied by --device).
    let device_profile = if device.is_some() || device_file.is_some() {
        if profile_given && opts.profile != CheckProfile::Game {
            return Err(format!(
                "invalid value '{}' for --profile: --device budgets need --profile game",
                opts.profile.name()
            ));
        }
        opts.profile = CheckProfile::Game;
        Some(crate::device::select(device, device_file.map(Path::new))?)
    } else {
        None
    };
    let t = Instant::now();
    let (scene, expectations) = load_input(input, units)?;
    let load_ms = t.elapsed().as_secs_f64() * 1000.0;
    let t = Instant::now();
    let report = check_scene(&scene, &opts);
    let check_ms = t.elapsed().as_secs_f64() * 1000.0;
    let text = report.to_compact_text();
    // A script's `expect(...)` lines, at --frame when given (else the timeline start or their own frame=).
    let t = Instant::now();
    let expect = (!expectations.is_empty()).then(|| verify_expectations(&scene, &expectations, opts.frame));
    let expect_ms = t.elapsed().as_secs_f64() * 1000.0;
    let t = Instant::now();
    let device = match &device_profile {
        Some((profile, source)) => Some(device_report(input, &scene, profile, source)?),
        None => None,
    };
    let device_ms = t.elapsed().as_secs_f64() * 1000.0;
    if json_mode() {
        report_field("check", serde_json::json!(report));
        report_field("text", serde_json::json!(text));
        report_field("load_ms", serde_json::json!(load_ms));
        report_field("check_ms", serde_json::json!(check_ms));
        if let Some(rep) = &expect {
            let mut v = serde_json::json!(rep);
            v["text"] = serde_json::json!(rep.to_compact_text());
            v["ms"] = serde_json::json!(expect_ms);
            report_field("expect", v);
        }
        if let Some(d) = &device {
            let mut v = serde_json::json!(d);
            v["text"] = serde_json::json!(d.to_compact_text());
            v["ms"] = serde_json::json!(device_ms);
            report_field("device", v);
        }
    } else {
        println!("{text}");
        if let Some(rep) = &expect {
            println!("{}", rep.to_compact_text());
        }
        let mut done = format!("DONE: load={load_ms:.2}ms check={check_ms:.2}ms");
        if let Some(d) = &device {
            println!("{}", d.to_compact_text());
            done.push_str(&format!(" device={device_ms:.2}ms"));
        }
        println!("{done}");
    }
    Ok(())
}

/// Device budgets of `input`: a `.glb` / `.gltf` as written, a scene as the `.glb` `eval --out` would write.
fn device_report(
    input: &str,
    scene: &Scene,
    profile: &crate::device::DeviceProfile,
    source: &str,
) -> Result<crate::device::DeviceReport, String> {
    let ext = Path::new(input)
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .unwrap_or_default();
    let (facts, bytes, measured) = match ext.as_str() {
        "glb" | "gltf" => {
            let (f, b) = crate::device::file_facts(Path::new(input))?;
            (f, b, "file")
        }
        "obj" | "stl" => {
            return Err(format!(
                "invalid value '{input}' for --device: device budgets measure glTF; pass the scene or a .glb"
            ))
        }
        _ => {
            let (f, b) = crate::device::scene_facts(scene, true)?;
            (f, b, "scene")
        }
    };
    Ok(crate::device::measure(&facts, bytes, profile, source, measured))
}

/// `neoblender measure <scene> --between A B | --ray x,y,z dx,dy,dz | --bounds A [...] [--frame F] [--json]`
pub(crate) fn cmd_measure(args: &[String]) -> Result<(), String> {
    enum Ask {
        Between(String, String),
        Ray([f64; 3], [f64; 3]),
        Bounds(String),
    }
    let mut input: Option<&str> = None;
    let (mut frame, mut units) = (None, None);
    let mut asks = Vec::new();
    let mut i = 0;
    while i < args.len() {
        if common_option(args, &mut i, &mut frame, &mut units)? {
            continue;
        }
        match args[i].as_str() {
            "--between" => {
                let (a, b) = (value(args, i, "--between")?, value(args, i + 1, "--between")?);
                asks.push(Ask::Between(a.into(), b.into()));
                i += 3;
            }
            "--ray" => {
                let o = vec3(value(args, i, "--ray")?, "--ray origin")?;
                let d = vec3(value(args, i + 1, "--ray")?, "--ray direction")?;
                asks.push(Ask::Ray(o, d));
                i += 3;
            }
            "--bounds" => {
                asks.push(Ask::Bounds(value(args, i, "--bounds")?.into()));
                i += 2;
            }
            f if f.starts_with('-') && f != "-" => {
                return Err(format!("unknown measure option '{f}' (run neoblender measure --help)"))
            }
            p if input.is_none() => {
                input = Some(p);
                i += 1;
            }
            other => {
                return Err(format!(
                    "unknown extra input '{other}' (usage: neoblender measure <scene> --between A B | --ray x,y,z dx,dy,dz | --bounds A)"
                ))
            }
        }
    }
    let input = input.ok_or("usage: neoblender measure <scene> --between A B | --ray x,y,z dx,dy,dz | --bounds A")?;
    if asks.is_empty() {
        return Err("measure requires --between A B, --ray x,y,z dx,dy,dz or --bounds A".into());
    }
    let t = Instant::now();
    let scene = load_scene(input, units)?;
    let load_ms = t.elapsed().as_secs_f64() * 1000.0;
    let t = Instant::now();
    let ev = evaluate_frame(&scene, frame.unwrap_or(scene.timeline.start_frame as f64));
    let mut results = Vec::new();
    for ask in &asks {
        results.push(match ask {
            Ask::Between(a, b) => Measurement::Between(measure_between(&scene, &ev, a, b)?),
            Ask::Ray(o, d) => Measurement::Ray(measure_ray(&scene, &ev, *o, *d)?),
            Ask::Bounds(a) => Measurement::Bounds(measure_bounds(&scene, &ev, a)?),
        });
    }
    let measure_ms = t.elapsed().as_secs_f64() * 1000.0;
    let text: Vec<String> = results.iter().map(|m| m.to_compact_text(scene.units)).collect();
    if json_mode() {
        report_field("measurements", serde_json::json!(results));
        report_field("units", serde_json::json!(scene.units));
        report_field("text", serde_json::json!(text.join("\n")));
        report_field("load_ms", serde_json::json!(load_ms));
        report_field("measure_ms", serde_json::json!(measure_ms));
    } else {
        println!("{}", text.join("\n"));
        println!("DONE: load={load_ms:.2}ms measure={measure_ms:.2}ms");
    }
    Ok(())
}
