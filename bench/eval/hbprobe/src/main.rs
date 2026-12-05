//! hbprobe — dump what HyperBlend itself thinks a script's scene is, for the eval scorer.
//!
//! Usage: hbprobe <script.hb> [--frames 0,30,60] [--out facts.json]
//!
//! The .glb is the deliverable the scorer voxelizes for rest-pose geometry. This probe exists because
//! the .glb is lossy for things the eval also checks: hb's glTF export carries no lights/cameras and
//! drops `ik()` tracks (only object TRS and FK bone rotations are exported). The probe evaluates the
//! scene with `neoblender_kernel::evaluate_frame` (the same evaluator the studio renderer / MP4 path uses) and
//! writes per-frame world matrices, posed bone heads/tails, skinned vertex positions and camera pose,
//! plus materials/lights/timeline. All lengths are converted to meters.

use neoblender_dsl::SceneSession;
use neoblender_ir::*;
use neoblender_kernel::evaluate_frame;
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;

fn r6(x: f64) -> f64 {
    (x * 1e6).round() / 1e6
}

fn v3(a: [f64; 3], s: f64) -> Value {
    json!([r6(a[0] * s), r6(a[1] * s), r6(a[2] * s)])
}

fn c3(a: [f32; 3]) -> Value {
    json!([r6(a[0] as f64), r6(a[1] as f64), r6(a[2] as f64)])
}

fn mat_json(m: &Mat4) -> Value {
    let mut out = Vec::with_capacity(16);
    for c in 0..4 {
        for r in 0..4 {
            out.push(r6(m.cols[c][r]));
        }
    }
    Value::from(out)
}

fn variant_name<T: std::fmt::Debug>(t: &T) -> String {
    let s = format!("{:?}", t);
    s.split(|c: char| c == ' ' || c == '{' || c == '(').next().unwrap_or("").to_string()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut script: Option<String> = None;
    let mut frames_arg: Option<String> = None;
    let mut out: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--frames" if i + 1 < args.len() => {
                frames_arg = Some(args[i + 1].clone());
                i += 2;
            }
            "--out" if i + 1 < args.len() => {
                out = Some(args[i + 1].clone());
                i += 2;
            }
            p => {
                script = Some(p.to_string());
                i += 1;
            }
        }
    }
    let Some(script) = script else {
        eprintln!("usage: hbprobe <script.hb> [--frames 0,30,60] [--out facts.json]");
        std::process::exit(2);
    };
    let src = match std::fs::read_to_string(&script) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("read {}: {}", script, e);
            std::process::exit(2);
        }
    };

    let mut session = SceneSession::new();
    if let Err(e) = session.eval_script(&src, true) {
        let v = json!({"ok": false, "error": e});
        emit(&v, out.as_deref());
        std::process::exit(1);
    }
    let scene = &session.scene;
    let us = scene.units.to_meters_scale();
    let unit_m = Mat4::from_scale(Vec3::splat(us));

    let frames: Vec<f64> = match frames_arg {
        Some(s) => s.split(',').filter_map(|x| x.trim().parse::<f64>().ok()).collect(),
        None => vec![scene.timeline.start_frame as f64],
    };

    // Meshes referenced by visible objects (local coordinates, scene units).
    let mut meshes = Map::new();
    let mut objects = Vec::new();
    for (id, obj) in &scene.objects {
        objects.push(json!({
            "id": id,
            "mesh": obj.mesh_id,
            "material": obj.material_id,
            "visible": obj.visible,
            "parent": obj.parent,
            "rig": obj.rig_attach.as_ref().map(|a| a.rig_id.clone()),
            "bone": obj.rig_attach.as_ref().and_then(|a| a.bone_name.clone()),
            "tags": obj.tags,
        }));
        if !obj.visible || meshes.contains_key(&obj.mesh_id) {
            continue;
        }
        if let Some(m) = scene.meshes.get(&obj.mesh_id) {
            let p: Vec<f64> = m.positions.iter().flat_map(|q| q.iter().map(|x| r6(*x))).collect();
            let ix: Vec<u32> = m.indices.iter().flat_map(|t| t.iter().copied()).collect();
            meshes.insert(obj.mesh_id.clone(), json!({"p": p, "i": ix}));
        }
    }

    let mut materials = Map::new();
    for (id, m) in &scene.materials {
        materials.insert(
            id.clone(),
            json!({
                "base_color": c3(m.base_color),
                "metallic": m.metallic,
                "roughness": m.roughness,
                "ior": m.ior,
                "transmission": m.transmission,
                "clearcoat": m.clearcoat,
                "emission": c3(m.emission),
                "emission_strength": m.emission_strength,
                "alpha": m.alpha,
                "procedural": variant_name(&m.procedural),
            }),
        );
    }

    let lights: Vec<Value> = scene
        .lights
        .iter()
        .map(|l| {
            let mut o = json!({"id": l.id, "energy": l.energy, "color": c3(l.color)});
            let m = o.as_object_mut().unwrap();
            match &l.kind {
                LightKind::Sun { direction, angle_deg } => {
                    m.insert("type".into(), json!("SUN"));
                    m.insert("direction".into(), v3(*direction, 1.0));
                    m.insert("angle_deg".into(), json!(angle_deg));
                }
                LightKind::Area { position, target, size } => {
                    m.insert("type".into(), json!("AREA"));
                    m.insert("position".into(), v3(*position, us));
                    m.insert("target".into(), v3(*target, us));
                    m.insert("size".into(), json!([size[0] * us, size[1] * us]));
                }
                LightKind::Point { position, radius } => {
                    m.insert("type".into(), json!("POINT"));
                    m.insert("position".into(), v3(*position, us));
                    m.insert("radius".into(), json!(radius * us));
                }
                LightKind::Spot { position, target, spot_deg, blend } => {
                    m.insert("type".into(), json!("SPOT"));
                    m.insert("position".into(), v3(*position, us));
                    m.insert("target".into(), v3(*target, us));
                    m.insert("spot_deg".into(), json!(spot_deg));
                    m.insert("blend".into(), json!(blend));
                }
            }
            o
        })
        .collect();

    let cameras: Vec<Value> = scene
        .cameras
        .iter()
        .map(|c| {
            json!({
                "id": c.id, "position": v3(c.position, us), "target": v3(c.target, us),
                "lens_mm": c.lens_mm, "sensor_width_mm": c.sensor_width_mm,
                "auto_frame": c.auto_frame.is_some(),
            })
        })
        .collect();

    let rigs: Vec<Value> = scene
        .rigs
        .values()
        .map(|r| {
            json!({
                "id": r.id,
                "bones": r.bones.iter().map(|b| json!({
                    "name": b.name, "parent": b.parent, "head": v3(b.head, us), "tail": v3(b.tail, us)
                })).collect::<Vec<_>>(),
            })
        })
        .collect();

    let tracks: Vec<Value> = scene
        .animations
        .iter()
        .map(|t| {
            let f0 = t.keyframes.first().map(|k| k.frame).unwrap_or(0.0);
            let f1 = t.keyframes.last().map(|k| k.frame).unwrap_or(0.0);
            json!({"target": t.target_id, "channel": variant_name(&t.channel), "n_keys": t.keyframes.len(), "frames": [f0, f1]})
        })
        .collect();

    let mut frames_out = Vec::new();
    for &f in &frames {
        let ev = evaluate_frame(scene, f);
        let mut objs = Map::new();
        let mut skinned = Map::new();
        for (id, obj) in &scene.objects {
            if !obj.visible {
                continue;
            }
            let Some(w) = ev.object_world.get(id) else { continue };
            let wm = unit_m.mul(w);
            objs.insert(id.clone(), mat_json(&wm));
            // Smooth-skinned meshes: replicate the renderer's linear blend skinning (neoblender-render bvh.rs).
            if let Some(att) = &obj.rig_attach {
                if att.bone_name.is_none() {
                    if let (Some(mesh), Some(rig)) = (scene.meshes.get(&obj.mesh_id), scene.rigs.get(&att.rig_id)) {
                        if mesh.skin_joints.len() == mesh.positions.len() && mesh.skin_weights.len() == mesh.positions.len() {
                            let deltas: Vec<Mat4> = rig
                                .bones
                                .iter()
                                .map(|b| ev.bone_world.get(&(att.rig_id.clone(), b.name.clone())).map(|x| x.0).unwrap_or(Mat4::IDENTITY))
                                .collect();
                            let mut flat = Vec::with_capacity(mesh.positions.len() * 3);
                            for (vi, p) in mesh.positions.iter().enumerate() {
                                let wp = w.transform_point(Vec3::from_array(*p));
                                let mut acc = Vec3::ZERO;
                                let mut ws = 0.0;
                                for k in 0..4 {
                                    let wt = mesh.skin_weights[vi][k] as f64;
                                    if wt > 1e-6 {
                                        if let Some(dm) = deltas.get(mesh.skin_joints[vi][k] as usize) {
                                            acc += dm.transform_point(wp) * wt;
                                            ws += wt;
                                        }
                                    }
                                }
                                let q = if ws > 1e-6 { acc / ws } else { wp };
                                flat.push(r6(q.x * us));
                                flat.push(r6(q.y * us));
                                flat.push(r6(q.z * us));
                            }
                            skinned.insert(id.clone(), Value::from(flat));
                        }
                    }
                }
            }
        }
        let mut bones: BTreeMap<String, Value> = BTreeMap::new();
        for ((rig, bone), (_, head, tail)) in &ev.bone_world {
            bones.insert(format!("{}/{}", rig, bone), json!({"head": v3(*head, us), "tail": v3(*tail, us)}));
        }
        let cam = scene.active_camera();
        frames_out.push(json!({
            "frame": f,
            "objects": objs,
            "skinned": skinned,
            "bones": bones,
            "camera": {"id": cam.id, "position": v3(ev.camera_pos, us), "target": v3(ev.camera_target, us), "lens_mm": cam.lens_mm},
        }));
    }

    let v = json!({
        "ok": true,
        "tool": "hb",
        "units_to_m": us,
        "timeline": {"fps": scene.timeline.fps, "start": scene.timeline.start_frame, "end": scene.timeline.end_frame},
        "objects": objects,
        "meshes": meshes,
        "materials": materials,
        "lights": lights,
        "cameras": cameras,
        "active_camera": scene.cameras.first().map(|c| c.id.clone()),
        "rigs": rigs,
        "tracks": tracks,
        "frames": frames_out,
    });
    emit(&v, out.as_deref());
}

fn emit(v: &Value, out: Option<&str>) {
    let s = serde_json::to_string(v).unwrap_or_else(|_| "{\"ok\":false}".into());
    match out {
        Some(p) => {
            if let Err(e) = std::fs::write(p, s) {
                eprintln!("write {}: {}", p, e);
                std::process::exit(2);
            }
        }
        None => println!("{}", s),
    }
}
