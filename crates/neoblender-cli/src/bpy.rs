//! Strict bpy compatibility front end; geometry and animation are evaluated by the native kernel.
use neoblender_bridge::BlenderBridge;
use neoblender_ir::*;
use neoblender_kernel::*;
use serde::Deserialize;
use serde_json::Value;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

#[derive(Deserialize)]
struct Description {
    objects: Vec<Object>,
    world_color: [f32; 3],
    world_strength: f32,
    timeline: Timeline,
    exports: Vec<Vec<String>>,
    settings: Settings,
}
#[derive(Deserialize)]
struct Settings {
    width: u32,
    height: u32,
    samples: u32,
    frame: u32,
    look: String,
    exposure: f32,
    denoise: bool,
}
#[derive(Deserialize)]
struct Object {
    name: String,
    kind: String,
    location: [f64; 3],
    rotation: [f64; 3],
    scale: [f64; 3],
    visible: bool,
    #[serde(flatten)]
    geometry: MeshGeometry,
    material: Option<Material>,
    #[serde(default)]
    tracks: std::collections::BTreeMap<String, Vec<BpyKey>>,
    #[serde(default)]
    data: Value,
    #[serde(default)]
    active_camera: bool,
}
#[derive(Deserialize)]
struct MeshGeometry {
    primitive: Option<(String, Vec<f64>)>,
    #[serde(default)]
    vertices: Vec<[f64; 3]>,
    #[serde(default)]
    faces: Vec<Vec<u32>>,
    #[serde(default)]
    smooth: bool,
    #[serde(default)]
    operations: Vec<Value>,
}
#[derive(Deserialize)]
struct BpyKey {
    frame: f64,
    value: [f64; 3],
    interpolation: String,
}
fn num(v: &Value, key: &str) -> Result<f64, String> {
    v[key].as_f64().ok_or_else(|| format!("missing {key}"))
}
fn vec3(v: &Value, key: &str) -> Result<[f64; 3], String> {
    serde_json::from_value(v[key].clone()).map_err(|e| e.to_string())
}
fn degrees(v: [f64; 3]) -> [f64; 3] {
    v.map(f64::to_degrees)
}
fn direction(rot: [f64; 3], v: [f64; 3]) -> [f64; 3] {
    Quat::from_euler_xyz_deg(degrees(rot))
        .rotate_vec3(Vec3::from_array(v))
        .to_array()
}
fn primitive(kind: &str, p: &[f64]) -> Result<TriMesh, String> {
    // Limits are applied before allocating or triangulating geometry.
    let segments = |n: f64| -> Result<u32, String> {
        if (3.0..=4096.0).contains(&n) && n.fract() == 0.0 {
            Ok(n as u32)
        } else {
            Err("unsupported segment count".into())
        }
    };
    Ok(match (kind, p) {
        ("cube", [s]) => make_box(*s, *s, *s),
        ("cylinder", [r, h, n]) => make_cylinder(*r, *h, segments(*n)?),
        ("cone", [a, b, h, n]) => make_cone(*a, *b, *h, segments(*n)?),
        ("sphere", [r, s, t]) => make_sphere(*r, segments(*s)?, segments(*t)?),
        ("torus", [r, s, a, b]) => make_torus(*r, *s, segments(*a)?, segments(*b)?),
        ("plane", [s]) => {
            let h = s / 2.0;
            TriMesh::new(
                vec![[-h, -h, 0.], [h, -h, 0.], [h, h, 0.], [-h, h, 0.]],
                vec![[0, 1, 2], [0, 2, 3]],
            )
        }
        _ => return Err(format!("unsupported primitive {kind}")),
    })
}
// Ear clipping in the dominant plane; preserve the original winding and reject non-planar faces.
fn triangulate_face(vertices: &[[f64; 3]], face: &[u32]) -> Result<Vec<[u32; 3]>, String> {
    if face.len() < 3 || face.len() > 4096 || face.iter().any(|&i| i as usize >= vertices.len()) {
        return Err("invalid polygon".into());
    }
    let p: Vec<_> = face.iter().map(|&i| Vec3::from_array(vertices[i as usize])).collect();
    let mut normal = Vec3::ZERO;
    for i in 0..p.len() {
        normal = normal + p[i].cross(p[(i + 1) % p.len()]);
    }
    let len = normal.length();
    if len < 1e-14 {
        return Err("degenerate polygon".into());
    }
    let n = normal * (1.0 / len);
    let diameter = p.iter().map(|v| (*v - p[0]).length()).fold(0.0f64, f64::max);
    if p.iter().any(|v| (*v - p[0]).dot(n).abs() > diameter * 1e-6 + 1e-9) {
        return Err("non-planar n-gon".into());
    }
    let a = n.to_array().map(f64::abs);
    let axis = if a[0] >= a[1] && a[0] >= a[2] {
        0
    } else if a[1] >= a[2] {
        1
    } else {
        2
    };
    let projected: Vec<_> = p
        .iter()
        .map(|v| {
            let q = v.to_array();
            [q[(axis + 1) % 3], q[(axis + 2) % 3]]
        })
        .collect();
    let cross = |i: usize, j: usize, k: usize| {
        let a = projected[i];
        let b = projected[j];
        let c = projected[k];
        (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    };
    let sign = n.to_array()[axis].signum();
    let eps = (diameter * diameter * 1e-12).max(1e-24);
    let mut ring: Vec<_> = (0..p.len()).collect();
    let mut result = Vec::new();
    while ring.len() > 3 {
        let mut ear = None;
        for i in 0..ring.len() {
            let a = ring[(i + ring.len() - 1) % ring.len()];
            let b = ring[i];
            let c = ring[(i + 1) % ring.len()];
            if sign * cross(a, b, c) <= eps {
                continue;
            }
            if ring.iter().any(|&k| {
                k != a
                    && k != b
                    && k != c
                    && sign * cross(a, b, k) >= -eps
                    && sign * cross(b, c, k) >= -eps
                    && sign * cross(c, a, k) >= -eps
            }) {
                continue;
            }
            ear = Some((i, [face[a], face[b], face[c]]));
            break;
        }
        let (i, t) = ear.ok_or("polygon cannot be triangulated without overlap")?;
        result.push(t);
        ring.remove(i);
    }
    result.push([face[ring[0]], face[ring[1]], face[ring[2]]]);
    Ok(result)
}
fn build_mesh(geometry: MeshGeometry, depth: usize) -> Result<TriMesh, String> {
    if depth > 32 {
        return Err("boolean operation nesting limit".into());
    }
    let mut mesh = if let Some((kind, p)) = geometry.primitive {
        primitive(&kind, &p)?
    } else {
        let mut tris = Vec::new();
        for f in geometry.faces {
            tris.extend(triangulate_face(&geometry.vertices, &f)?);
        }
        TriMesh::new(geometry.vertices, tris)
    };
    for op in geometry.operations {
        match op["type"].as_str().unwrap_or("") {
            "TRANSFORM" => mesh.transform(
                &Transform {
                    translation: vec3(&op, "location")?,
                    rotation_deg: degrees(vec3(&op, "rotation")?),
                    scale: vec3(&op, "scale")?,
                }
                .to_mat4(),
            ),
            "BEVEL" => mesh = bevel_mesh(&mesh, num(&op, "width")?, &Selector::All, num(&op, "segments")? as u32),
            "ARRAY" => {
                let mut offset = [0.; 3];
                if op["use_relative_offset"].as_bool() == Some(true) {
                    let size = mesh.aabb().size().to_array();
                    let rel = vec3(&op, "relative_offset_displace")?;
                    for i in 0..3 {
                        offset[i] += size[i] * rel[i];
                    }
                }
                if op["use_constant_offset"].as_bool() == Some(true) {
                    let a = vec3(&op, "constant_offset_displace")?;
                    for i in 0..3 {
                        offset[i] += a[i];
                    }
                }
                mesh = array_linear(&mesh, num(&op, "count")? as u32, offset);
            }
            "DECIMATE" => mesh = decimate_mesh(&mesh, num(&op, "ratio")?),
            "SOLIDIFY" => mesh = shell_mesh(&mesh, num(&op, "thickness")?, None),
            "BOOLEAN" => {
                let operand: MeshGeometry = serde_json::from_value(op["tool"].clone()).map_err(|e| e.to_string())?;
                let mut tool = build_mesh(operand, depth + 1)?;
                let transform = |key: &str| -> Result<Mat4, String> {
                    let t = &op[key];
                    Ok(Transform {
                        translation: vec3(t, "location")?,
                        rotation_deg: degrees(vec3(t, "rotation")?),
                        scale: vec3(t, "scale")?,
                    }
                    .to_mat4())
                };
                let relative = transform("target_transform")?
                    .inverse()
                    .ok_or("singular boolean target transform")?
                    .mul(&transform("tool_transform")?);
                tool.transform(&relative);
                let operation = match op["operation"].as_str() {
                    Some("DIFFERENCE") => CsgOp::Difference,
                    Some("UNION") => CsgOp::Union,
                    Some("INTERSECT") => CsgOp::Intersect,
                    _ => return Err("unsupported boolean operator".into()),
                };
                if !mesh.is_watertight() || !tool.is_watertight() {
                    return Err("boolean requires closed operands".into());
                }
                mesh = csg_boolean(&mesh, &tool, operation);
                if !mesh.is_watertight() {
                    return Err("boolean produced non-watertight geometry".into());
                }
            }
            _ => return Err("unsupported mesh operation".into()),
        }
    }
    mesh.smooth_angle_deg = if geometry.smooth { 180. } else { 0. };
    mesh.compute_normals(mesh.smooth_angle_deg);
    Ok(mesh)
}
fn native(description: Description) -> Result<(Scene, Vec<String>), String> {
    let mut scene = Scene::new();
    scene.environment.preset = EnvPreset::Solid;
    scene.environment.bg_color = description.world_color;
    scene.environment.strength = description.world_strength;
    scene.timeline = description.timeline;
    for obj in description.objects {
        let transform = Transform {
            translation: obj.location,
            rotation_deg: degrees(obj.rotation),
            scale: obj.scale,
        };
        match obj.kind.as_str() {
            "MESH" => {
                let mesh = build_mesh(obj.geometry, 0)?;
                let id = obj.name;
                let m = obj.material.unwrap_or_default();
                let material_id = m.name.clone();
                scene.materials.insert(material_id.clone(), m);
                scene.meshes.insert(id.clone(), mesh);
                scene.objects.insert(
                    id.clone(),
                    SceneObject {
                        id: id.clone(),
                        mesh_id: id.clone(),
                        material_id,
                        transform,
                        parent: None,
                        rig_attach: None,
                        visible: obj.visible,
                        collection: "Scene".into(),
                        tags: vec![],
                    },
                );
                for (channel, keys) in obj.tracks {
                    let channel = match channel.as_str() {
                        "location" => AnimChannel::Translation,
                        "rotation_euler" => AnimChannel::RotationDeg,
                        "scale" => AnimChannel::Scale,
                        _ => return Err("unsupported animation channel".into()),
                    };
                    let mut keyframes = Vec::new();
                    for k in keys {
                        if !matches!(k.interpolation.as_str(), "LINEAR" | "CONSTANT" | "BEZIER") {
                            return Err("unsupported interpolation".into());
                        }
                        keyframes.push(Keyframe {
                            frame: k.frame,
                            value: if channel == AnimChannel::RotationDeg {
                                degrees(k.value)
                            } else {
                                k.value
                            },
                            easing: Easing::from_name(&k.interpolation),
                        });
                    }
                    scene.animations.push(AnimTrack {
                        target_id: id.clone(),
                        channel,
                        keyframes,
                    });
                }
            }
            "CAMERA" => {
                if obj.data["type"] != "PERSP" {
                    return Err("orthographic/panoramic camera".into());
                }
                let d = direction(obj.rotation, [0., 0., -1.]);
                let up = direction(obj.rotation, [0., 1., 0.]);
                let camera = Camera {
                    id: obj.name,
                    position: obj.location,
                    target: std::array::from_fn(|i| obj.location[i] + d[i]),
                    up,
                    lens_mm: num(&obj.data, "lens")?,
                    sensor_width_mm: num(&obj.data, "sensor_width")?,
                    dof_fstop: None,
                    dof_focus_dist: None,
                    auto_frame: None,
                };
                if obj.active_camera {
                    scene.cameras.insert(0, camera)
                } else {
                    scene.cameras.push(camera)
                }
            }
            "LIGHT" => {
                let d = direction(obj.rotation, [0., 0., -1.]);
                let target = std::array::from_fn(|i| obj.location[i] + d[i]);
                let data = &obj.data;
                let kind = match data["type"].as_str().unwrap_or("") {
                    "SUN" => LightKind::Sun {
                        direction: d,
                        angle_deg: num(data, "angle")?.to_degrees(),
                    },
                    "AREA" => LightKind::Area {
                        position: obj.location,
                        target,
                        size: [
                            num(data, "size")?,
                            if data["shape"] == "RECTANGLE" {
                                num(data, "size_y")?
                            } else {
                                num(data, "size")?
                            },
                        ],
                    },
                    "POINT" => LightKind::Point {
                        position: obj.location,
                        radius: num(data, "shadow_soft_size")?,
                    },
                    "SPOT" => LightKind::Spot {
                        position: obj.location,
                        target,
                        spot_deg: num(data, "spot_size")?.to_degrees(),
                        blend: num(data, "spot_blend")?,
                    },
                    _ => return Err("unsupported light".into()),
                };
                scene.lights.push(Light {
                    id: obj.name,
                    kind,
                    color: serde_json::from_value(data["color"].clone()).map_err(|e| e.to_string())?,
                    energy: num(data, "energy")? as f32,
                });
            }
            _ => return Err("unsupported object kind".into()),
        }
    }
    let s = description.settings;
    let mut args = vec![
        "-W".into(),
        s.width.to_string(),
        "-H".into(),
        s.height.to_string(),
        "-s".into(),
        s.samples.to_string(),
        "--frame".into(),
        s.frame.to_string(),
        "--look".into(),
        s.look,
        "--exposure".into(),
        s.exposure.to_string(),
    ];
    if !s.denoise {
        args.push("--no-denoise".into());
    }
    for e in description.exports {
        args.extend(e);
    }
    Ok((scene, args))
}
fn capture(src: &str) -> Result<(Scene, Vec<String>), String> {
    let mut child = Command::new(std::env::var("NEOBLENDER_PYTHON").unwrap_or_else(|_| "python3".into()))
        .args(["-I", "-c", include_str!("../../../neoblender_bridge/compat.py")])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .map_err(|e| e.to_string())?;
    child
        .stdin
        .take()
        .ok_or("python stdin")?
        .write_all(src.as_bytes())
        .map_err(|e| e.to_string())?;
    let output = child.wait_with_output().map_err(|e| e.to_string())?;
    let v: Value = serde_json::from_slice(&output.stdout).map_err(|e| format!("compat process: {e}"))?;
    if v["ok"] != true {
        return Err(v["reason"].as_str().unwrap_or("unsupported script").to_owned());
    }
    native(serde_json::from_value(v["description"].clone()).map_err(|e| e.to_string())?)
}

pub(crate) fn run(args: &[String]) -> Result<(), String> {
    let script=args.first().ok_or("usage: neoblender bpy script.py [--native-only|--blender-only] [--ir scene.json] [--out scene.glb] [--pathtrace out.png]")?;
    let src = std::fs::read_to_string(script).map_err(|e| e.to_string())?;
    let mut extra = Vec::new();
    let mut ir = None;
    let mut native_only = false;
    let mut blender_only = false;
    let mut check_native = false;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--native-only" => native_only = true,
            "--blender-only" => blender_only = true,
            "--check-native" => {
                native_only = true;
                check_native = true;
            }
            "--ir" => {
                i += 1;
                ir = Some(args.get(i).ok_or("--ir requires path")?.clone());
            }
            _ => extra.push(args[i].clone()),
        }
        i += 1;
    }
    let result = if blender_only {
        Err("Blender explicitly requested".into())
    } else {
        capture(&src)
    };
    match result {
        Ok((scene, mut render_args)) => {
            eprintln!("BPY: native NeoBlender kernel");
            if check_native {
                if ir.is_some() || !extra.is_empty() {
                    return Err("--check-native cannot be combined with output flags".into());
                }
                println!("BPY: native scene check passed ({} objects)", scene.objects.len());
                return Ok(());
            }
            if let Some(path) = ir {
                std::fs::write(path, serde_json::to_vec(&scene).map_err(|e| e.to_string())?)
                    .map_err(|e| e.to_string())?;
            }
            render_args.extend(extra);
            super::cmd_eval_scene(&render_args, Some(scene))
        }
        Err(reason) => {
            if native_only || ir.is_some() {
                return Err(format!("native bpy unsupported: {reason}"));
            }
            eprintln!("BPY: resident Blender fallback ({reason})");
            let b = BlenderBridge::discover(None)?;
            // Execute only once in a clean Blender session. Relative output paths are resolved in the caller's cwd.
            let cwd = serde_json::to_string(&std::env::current_dir().map_err(|e| e.to_string())?.to_string_lossy())
                .map_err(|e| e.to_string())?;
            let script_name = serde_json::to_string(
                &std::fs::canonicalize(script)
                    .map_err(|e| e.to_string())?
                    .to_string_lossy(),
            )
            .map_err(|e| e.to_string())?;
            let src_literal = serde_json::to_string(&src).map_err(|e| e.to_string())?;
            let mut code=format!("import bpy, os\nbpy.ops.wm.read_factory_settings(use_empty=False)\n_previous_cwd = os.getcwd()\ntry:\n    os.chdir({cwd})\n    exec(compile({src_literal}, {script_name}, 'exec'), {{'__name__': '__main__', '__file__': {script_name}}})\nfinally:\n    os.chdir(_previous_cwd)\n");
            let mut i = 0;
            let mut width = 800;
            let mut height = 600;
            let mut samples = 32;
            let mut frame = 1;
            let mut still = None;
            let mut video = None;
            while i < extra.len() {
                let opt = extra[i].as_str();
                let v = extra.get(i + 1).ok_or_else(|| format!("missing argument to {opt}"))?;
                match opt {
                    "--out" | "--blend" => {
                        let output = std::env::current_dir().map_err(|e| e.to_string())?.join(v);
                        let p = serde_json::to_string(&output.to_string_lossy()).map_err(|e| e.to_string())?;
                        match Path::new(v).extension().and_then(|x| x.to_str()) {
                            Some("glb") => code.push_str(&format!(
                                "\nbpy.ops.export_scene.gltf(filepath={p}, export_format='GLB')\n"
                            )),
                            Some("blend") => code.push_str(&format!("\nbpy.ops.wm.save_as_mainfile(filepath={p})\n")),
                            _ => return Err("fallback supports .blend or .glb export".into()),
                        }
                    }
                    "--pathtrace" | "--cycles" => still = Some(v),
                    "--mp4" => video = Some(v),
                    "-W" | "--width" => width = v.parse().map_err(|_| "invalid width")?,
                    "-H" | "--height" => height = v.parse().map_err(|_| "invalid height")?,
                    "-s" | "--samples" => samples = v.parse().map_err(|_| "invalid samples")?,
                    "--frame" => frame = v.parse().map_err(|_| "invalid frame")?,
                    _ => return Err(format!("unsupported fallback option {opt}")),
                }
                i += 2;
            }
            let out = b.exec_bpy(&code, None)?;
            print!("{out}");
            if let Some(p) = still {
                b.render_still(
                    None,
                    Path::new(p),
                    neoblender_bridge::BlenderEngine::Cycles,
                    width,
                    height,
                    samples,
                    frame,
                )?;
            }
            if let Some(p) = video {
                b.render_animation(
                    None,
                    Path::new(p),
                    neoblender_bridge::BlenderEngine::Cycles,
                    width,
                    height,
                    samples,
                )?;
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn native_bpy_smoke() {
        let (scene, _) = capture(include_str!("../../../examples/05_bpy_compat.py")).unwrap();
        assert_eq!(scene.objects.len(), 1);
        assert_eq!(scene.cameras.len(), 1);
        assert_eq!(scene.lights.len(), 1);
        assert_eq!(scene.animations.len(), 1);
        assert!(scene.meshes.values().next().unwrap().is_watertight());
    }
    #[test]
    fn unsupported_bpy_does_not_emit_partial_scene() {
        let source = "import bpy\nbpy.ops.wm.read_factory_settings(use_empty=True)\nbpy.ops.mesh.primitive_cube_add()\nbpy.ops.mesh.primitive_monkey_add()";
        assert!(capture(source).is_err());
    }
    #[test]
    fn nonterminal_export_requires_fallback() {
        let source = "import bpy\nbpy.ops.wm.read_factory_settings(use_empty=True)\nbpy.ops.mesh.primitive_cube_add()\nbpy.ops.export_scene.gltf(filepath='unused.glb')\nbpy.context.object.location.x=3";
        assert!(capture(source)
            .unwrap_err()
            .contains("scene changed after deferred export"));
    }
    #[test]
    fn boolean_modifier_uses_snapshot_and_relative_transform() {
        let source = r#"import bpy
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_cube_add(size=2,location=(3,0,0))
target=bpy.context.object
bpy.ops.mesh.primitive_cube_add(size=1,location=(3,0,0.8))
tool=bpy.context.object
mod=target.modifiers.new('cut','BOOLEAN')
mod.object=tool
bpy.context.view_layer.objects.active=target
bpy.ops.object.modifier_apply(modifier=mod.name)
bpy.data.objects.remove(tool,do_unlink=True)
"#;
        let (scene, _) = capture(source).unwrap();
        assert_eq!(scene.objects.len(), 1);
        let mesh = scene.meshes.values().next().unwrap();
        assert!(mesh.is_watertight());
        assert!((mesh.topology_stats().volume - 7.3).abs() < 1e-6);
    }
    #[test]
    fn uniform_polygon_shading_and_partial_keyframes() {
        let source = r#"import bpy
from bpy_extras import anim_utils
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_uv_sphere_add()
o=bpy.context.object
for p in o.data.polygons: p.use_smooth=True
o.keyframe_insert('location',index=0,frame=1)
o.location.x=2
o.keyframe_insert('location',index=0,frame=2)
ad=o.animation_data
for f in anim_utils.action_get_channelbag_for_slot(ad.action,ad.action_slot).fcurves:
    for k in f.keyframe_points: k.interpolation='LINEAR'
"#;
        let (scene, _) = capture(source).unwrap();
        assert_eq!(scene.meshes.values().next().unwrap().smooth_angle_deg, 180.);
        assert_eq!(scene.animations[0].keyframes[1].value, [2., 0., 0.]);
    }
    #[test]
    fn concave_face_preserves_area() {
        let pts = [[0., 0., 0.], [2., 0., 0.], [2., 2., 0.], [1., 1., 0.], [0., 2., 0.]];
        let f = triangulate_face(&pts, &[0, 1, 2, 3, 4]).unwrap();
        assert_eq!(f.len(), 3);
        assert!((TriMesh::new(pts.to_vec(), f).topology_stats().surface_area - 3.).abs() < 1e-9);
    }
}
