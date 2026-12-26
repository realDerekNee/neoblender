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
    #[serde(default)]
    rigs: Vec<BpyRig>,
    world_color: [f32; 3],
    world_strength: f32,
    timeline: Timeline,
    exports: Vec<Vec<String>>,
    settings: Settings,
    /// Why a default-option glTF export (`--out x.glb` without the script's own
    /// export call) would differ from Blender's, e.g. unapplied modifiers.
    #[serde(default)]
    default_glb_unsupported: Option<String>,
    /// Why a render or `.blend` requested on the command line would differ from
    /// Blender's (the native scene holds the source glTF export's evaluation).
    #[serde(default)]
    default_render_unsupported: Option<String>,
}
#[derive(Deserialize)]
struct BpyRigOrigin {
    location: [f64; 3],
    rotation: [f64; 3],
    scale: [f64; 3],
}
#[derive(Deserialize)]
struct BpyIkTrack {
    tip_bone: String,
    chain_count: u32,
    keyframes: Vec<BpyKey>,
}
#[derive(Deserialize)]
struct BpyRig {
    id: String,
    origin: BpyRigOrigin,
    bones: Vec<Bone>,
    #[serde(default)]
    ik_tracks: Vec<BpyIkTrack>,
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
    #[serde(default)]
    parent: Option<String>,
    #[serde(default)]
    rig_attach: Option<RigAttachment>,
    #[serde(flatten)]
    geometry: MeshGeometry,
    material: Option<Material>,
    #[serde(default)]
    tracks: std::collections::BTreeMap<String, Vec<BpyKey>>,
    #[serde(default)]
    data: Value,
    #[serde(default)]
    active_camera: bool,
    #[serde(default)]
    camera_samples: Vec<CameraSample>,
}
#[derive(Deserialize)]
struct CameraSample {
    frame: f64,
    position: [f64; 3],
    target: [f64; 3],
    #[serde(default)]
    up: Option<[f64; 3]>,
    /// The pose needs its own up vector (roll, or looking straight up/down).
    #[serde(default)]
    rolled: bool,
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
    /// Smooth faces with edges sharper than this angle (radians) split, like
    /// Blender's "Smooth by Angle" modifier on the evaluated mesh.
    #[serde(default)]
    smooth_angle: Option<f64>,
    #[serde(default)]
    face_smooth: Vec<bool>,
    #[serde(default)]
    sharp_edges: Vec<[u32; 2]>,
    #[serde(default)]
    operations: Vec<Value>,
    #[serde(default)]
    skin_joints: Vec<[u16; 4]>,
    #[serde(default)]
    skin_weights: Vec<[f32; 4]>,
}
#[derive(Deserialize)]
struct BpyKey {
    frame: f64,
    value: [f64; 3],
    interpolation: String,
}
fn animation_track(id: &str, channel: AnimChannel, keys: Vec<BpyKey>) -> Result<AnimTrack, String> {
    let mut keyframes = Vec::with_capacity(keys.len());
    for k in keys {
        if !matches!(k.interpolation.as_str(), "LINEAR" | "CONSTANT" | "BEZIER") {
            return Err(format!("unsupported interpolation '{}' for {id}", k.interpolation));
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
    Ok(AnimTrack {
        target_id: id.to_owned(),
        channel,
        keyframes,
    })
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
        ("cylinder", [r, h, n]) => polygons_to_mesh(blender_cone(*r, *r, *h, segments(*n)?)?)?,
        ("cone", [a, b, h, n]) => polygons_to_mesh(blender_cone(*a, *b, *h, segments(*n)?)?)?,
        ("sphere", [r, s, t]) => polygons_to_mesh(blender_uv_sphere(*r, segments(*s)?, segments(*t)?)?)?,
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
type Polygons = (Vec<[f64; 3]>, Vec<Vec<u32>>);
fn polygons_to_mesh((vertices, faces): Polygons) -> Result<TriMesh, String> {
    let mut tris = Vec::new();
    for f in &faces {
        tris.extend(triangulate_face(&vertices, f)?);
    }
    Ok(TriMesh::new(vertices, tris))
}
/// Blender's `primitive_cylinder_add`/`primitive_cone_add` layout (dumped from 5.3):
/// rings start at +Y and run clockwise seen from +Z (x = r sin, y = r cos), caps are
/// n-gons without a centre vertex; cylinders/frustums interleave bottom/top vertices,
/// a cone lists its ring then the apex, an inverted cone the apex first.
fn blender_cone(r1: f64, r2: f64, depth: f64, n: u32) -> Result<Polygons, String> {
    if !(r1 >= 0.0 && r2 >= 0.0 && depth > 0.0) || (r1 == 0.0 && r2 == 0.0) || !(r1 + r2 + depth).is_finite() {
        return Err("cone dimensions".into());
    }
    let n = n as usize;
    let h = depth / 2.0;
    let at = |r: f64, i: usize, z: f64| {
        let a = std::f64::consts::TAU * i as f64 / n as f64;
        [r * a.sin(), r * a.cos(), z]
    };
    let ring = |i: usize| (i % n) as u32;
    let mut v = Vec::new();
    let mut f = Vec::new();
    if r1 > 0.0 && r2 > 0.0 {
        for i in 0..n {
            v.push(at(r1, i, -h));
            v.push(at(r2, i, h));
        }
        for i in 0..n {
            let (b0, b1) = (2 * ring(i), 2 * ring(i + 1));
            f.push(vec![b0, b0 + 1, b1 + 1, b1]);
        }
        f.push((0..n as u32).rev().map(|i| 2 * i + 1).collect());
        f.push((0..n as u32).map(|i| 2 * i).collect());
    } else if r2 == 0.0 {
        v.extend((0..n).map(|i| at(r1, i, -h)));
        v.push([0.0, 0.0, h]);
        let apex = n as u32;
        f.extend((0..n).map(|i| vec![ring(i), apex, ring(i + 1)]));
        f.push((0..n as u32).collect());
    } else {
        v.push([0.0, 0.0, -h]);
        v.extend((0..n).map(|i| at(r2, i, h)));
        f.extend((0..n).map(|i| vec![0, ring(i) + 1, ring(i + 1) + 1]));
        f.push((0..n as u32).rev().map(|i| i + 1).collect());
    }
    Ok((v, f))
}
/// Blender's `primitive_uv_sphere_add` geometry: poles on the Z axis, rings from +Y
/// clockwise (x = r sin, y = r cos) like the cylinder; quads with pole triangle fans.
fn blender_uv_sphere(r: f64, segments: u32, rings: u32) -> Result<Polygons, String> {
    if !(r > 0.0 && r.is_finite()) || segments as u64 * rings as u64 > 1_000_000 {
        return Err("sphere dimensions".into());
    }
    let (n, m) = (segments as usize, rings as usize);
    let mut v = vec![[0.0, 0.0, r]];
    for j in 1..m {
        let phi = std::f64::consts::PI * j as f64 / m as f64;
        for i in 0..n {
            let a = std::f64::consts::TAU * i as f64 / n as f64;
            v.push([r * phi.sin() * a.sin(), r * phi.sin() * a.cos(), r * phi.cos()]);
        }
    }
    let south = v.len() as u32;
    v.push([0.0, 0.0, -r]);
    let at = |j: usize, i: usize| (1 + (j - 1) * n + i % n) as u32;
    let mut f = Vec::new();
    for i in 0..n {
        f.push(vec![0, at(1, i + 1), at(1, i)]);
        for j in 1..m - 1 {
            f.push(vec![at(j, i), at(j, i + 1), at(j + 1, i + 1), at(j + 1, i)]);
        }
        f.push(vec![south, at(m - 1, i), at(m - 1, i + 1)]);
    }
    Ok((v, f))
}
// Ear clipping in the dominant plane; non-planar quads use Blender-style diagonal tessellation.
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
    if p.len() > 4 && p.iter().any(|v| (*v - p[0]).dot(n).abs() > diameter * 1e-6 + 1e-9) {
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
    // A convex quad is evaluated with the (0,2) diagonal unless that
    // split creates a folded/degenerate triangle. Concave quads go through ear clipping.
    if p.len() == 4 && (0..4).all(|i| sign * cross(i, (i + 1) % 4, (i + 2) % 4) > eps) {
        return Ok(vec![[face[0], face[1], face[2]], [face[0], face[2], face[3]]]);
    }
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
fn affine(v: &Value) -> Result<Mat4, String> {
    let rows: [[f64; 4]; 4] = serde_json::from_value(v.clone()).map_err(|e| e.to_string())?;
    if rows.iter().flatten().any(|v| !v.is_finite()) || rows[3] != [0., 0., 0., 1.] {
        return Err("non-affine transform".into());
    }
    Ok(Mat4 {
        cols: std::array::from_fn(|i| std::array::from_fn(|j| rows[j][i])),
    })
}

// Split vertices into smooth fans at original polygon boundaries, not at
// tessellation diagonals. This preserves both flat and sharp-edge shading.
fn polygon_mesh(geom: &MeshGeometry) -> Result<TriMesh, String> {
    let weighted = !geom.skin_joints.is_empty();
    if weighted
        && (geom.skin_joints.len() != geom.vertices.len()
            || geom.skin_weights.len() != geom.vertices.len()
            || !geom.operations.is_empty())
    {
        return Err("invalid explicit skin weights".into());
    }
    let split = !geom.face_smooth.is_empty();
    if !split {
        let mut tris = Vec::new();
        for f in &geom.faces {
            tris.extend(triangulate_face(&geom.vertices, f)?);
        }
        let mut mesh = TriMesh::new(geom.vertices.clone(), tris);
        mesh.skin_joints = geom.skin_joints.clone();
        mesh.skin_weights = geom.skin_weights.clone();
        return Ok(mesh);
    }
    if geom.face_smooth.len() != geom.faces.len() || !geom.operations.is_empty() {
        return Err("invalid per-face smoothing or topology operation".into());
    }
    use std::collections::{HashMap, HashSet};
    let edge = |a, b| if a < b { (a, b) } else { (b, a) };
    let sharp: HashSet<_> = geom.sharp_edges.iter().map(|&[a, b]| edge(a, b)).collect();
    let mut parent = Vec::new();
    let mut offsets = Vec::new();
    let mut by_edge: HashMap<_, Vec<(usize, usize, usize)>> = HashMap::new();
    let mut triangles = Vec::new();
    for (i, f) in geom.faces.iter().enumerate() {
        let offset = parent.len();
        offsets.push(offset);
        parent.extend(offset..offset + f.len());
        triangles.push(triangulate_face(&geom.vertices, f)?);
        if f.iter().collect::<HashSet<_>>().len() != f.len() {
            return Err("duplicate polygon vertex".into());
        }
        if geom.face_smooth[i] {
            for j in 0..f.len() {
                let k = (j + 1) % f.len();
                let (a, b) = (f[j], f[k]);
                let corners = if a < b {
                    (offset + j, offset + k)
                } else {
                    (offset + k, offset + j)
                };
                by_edge.entry(edge(a, b)).or_default().push((i, corners.0, corners.1));
            }
        }
    }
    fn root(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    for (edge, faces) in by_edge {
        if !sharp.contains(&edge) && faces.len() == 2 {
            let (_, a, b) = faces[0];
            let (_, c, d) = faces[1];
            let (a, b, c, d) = (
                root(&mut parent, a),
                root(&mut parent, b),
                root(&mut parent, c),
                root(&mut parent, d),
            );
            parent[a] = c;
            parent[b] = d;
        }
    }
    let mut verts = Vec::new();
    let mut skin_joints = Vec::new();
    let mut skin_weights = Vec::new();
    let mut normals = Vec::<Vec3>::new();
    let mut tris = Vec::new();
    let mut remap = HashMap::new();
    for ((f, triangles), offset) in geom.faces.iter().zip(triangles).zip(offsets) {
        let mut corner_map = HashMap::new();
        let positions: Vec<_> = f.iter().map(|&v| Vec3::from_array(geom.vertices[v as usize])).collect();
        let polygon_normal = (0..positions.len()).fold(Vec3::ZERO, |n, i| {
            n + positions[i].cross(positions[(i + 1) % positions.len()])
        });
        let polygon_normal = polygon_normal / polygon_normal.length();
        for (i, &v) in f.iter().enumerate() {
            let r = root(&mut parent, offset + i);
            let id = *remap.entry(r).or_insert_with(|| {
                let id = verts.len() as u32;
                verts.push(geom.vertices[v as usize]);
                if weighted {
                    skin_joints.push(geom.skin_joints[v as usize]);
                    skin_weights.push(geom.skin_weights[v as usize]);
                }
                normals.push(Vec3::ZERO);
                id
            });
            let p = positions[i];
            let a = positions[(i + positions.len() - 1) % positions.len()] - p;
            let b = positions[(i + 1) % positions.len()] - p;
            let angle = (a.dot(b) / (a.length() * b.length()).max(1e-20)).clamp(-1., 1.).acos();
            normals[id as usize] += polygon_normal * angle;
            corner_map.insert(v, id);
        }
        tris.extend(triangles.into_iter().map(|tri| tri.map(|v| corner_map[&v])));
    }
    let mut mesh = TriMesh::new(verts, tris);
    mesh.skin_joints = skin_joints;
    mesh.skin_weights = skin_weights;
    mesh.normals = normals
        .into_iter()
        .zip(mesh.normals)
        .map(|(n, fallback)| {
            if n.length() > 1e-12 {
                (n / n.length()).to_array()
            } else {
                fallback
            }
        })
        .collect();
    mesh.smooth_angle_deg = 180.;
    mesh.compute_box_uvs();
    Ok(mesh)
}

fn build_mesh(geometry: MeshGeometry, depth: usize) -> Result<TriMesh, String> {
    let result = build_mesh_inner(&geometry, depth, false);
    if result
        .as_ref()
        .is_err_and(|e| e == "boolean produced non-watertight geometry")
        && geometry.operations.iter().any(|op| op["operation"] == "UNION")
    {
        return build_mesh_inner(&geometry, depth, true);
    }
    result
}
fn build_mesh_inner(geometry: &MeshGeometry, depth: usize, serial_union: bool) -> Result<TriMesh, String> {
    if depth > 32 {
        return Err("boolean operation nesting limit".into());
    }
    let mut mesh = if let Some((kind, p)) = &geometry.primitive {
        primitive(kind, p)?
    } else {
        polygon_mesh(geometry)?
    };
    for op in &geometry.operations {
        match op["type"].as_str().unwrap_or("") {
            "TRANSFORM" => mesh.transform(
                &Transform {
                    translation: vec3(op, "location")?,
                    rotation_deg: degrees(vec3(op, "rotation")?),
                    scale: vec3(op, "scale")?,
                }
                .to_mat4(),
            ),
            "AFFINE" => mesh.transform(&affine(&op["matrix"])?),
            "MERGE" => {
                let source: MeshGeometry = serde_json::from_value(op["geometry"].clone()).map_err(|e| e.to_string())?;
                let mut source = build_mesh(source, depth + 1)?;
                source.transform(&affine(&op["matrix"])?);
                mesh.merge(&source);
            }
            "BEVEL" => mesh = bevel_mesh(&mesh, num(op, "width")?, &Selector::All, num(op, "segments")? as u32),
            "ARRAY" => {
                let mut offset = [0.; 3];
                if op["use_relative_offset"].as_bool() == Some(true) {
                    let size = mesh.aabb().size().to_array();
                    let rel = vec3(op, "relative_offset_displace")?;
                    for i in 0..3 {
                        offset[i] += size[i] * rel[i];
                    }
                }
                if op["use_constant_offset"].as_bool() == Some(true) {
                    let a = vec3(op, "constant_offset_displace")?;
                    for i in 0..3 {
                        offset[i] += a[i];
                    }
                }
                mesh = array_linear(&mesh, num(op, "count")? as u32, offset);
            }
            "DECIMATE" => mesh = decimate_mesh(&mesh, num(op, "ratio")?),
            "SOLIDIFY" => mesh = shell_mesh(&mesh, num(op, "thickness")?, None),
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
                mesh = if serial_union && operation == CsgOp::Union {
                    union_disjoint_components(&mesh, &tool).unwrap_or_else(|| csg_boolean(&mesh, &tool, operation))
                } else {
                    csg_boolean(&mesh, &tool, operation)
                };
                if !mesh.is_watertight() {
                    return Err("boolean produced non-watertight geometry".into());
                }
            }
            _ => return Err("unsupported mesh operation".into()),
        }
    }
    mesh.smooth_angle_deg = match geometry.smooth_angle {
        Some(angle) if geometry.smooth => angle.to_degrees(),
        _ if geometry.smooth => 180.,
        _ => 0.,
    };
    if geometry.face_smooth.is_empty() {
        mesh.compute_normals(mesh.smooth_angle_deg);
    }
    Ok(mesh)
}
fn native(description: Description) -> Result<(Scene, Vec<String>), String> {
    let mut scene = Scene::new();
    scene.environment.preset = EnvPreset::Solid;
    scene.environment.bg_color = description.world_color;
    scene.environment.strength = description.world_strength;
    scene.timeline = description.timeline;
    let mut camera_specs = std::collections::BTreeMap::new();
    let aspect = description.settings.width as f64 / description.settings.height.max(1) as f64;
    let include_cameras = description
        .exports
        .iter()
        .flatten()
        .any(|v| v == "--include-cameras-glb");
    for rig in description.rigs {
        let rig_id = rig.id.clone();
        scene.rigs.insert(
            rig_id.clone(),
            Rig {
                id: rig_id.clone(),
                origin: Transform {
                    translation: rig.origin.location,
                    rotation_deg: degrees(rig.origin.rotation),
                    scale: rig.origin.scale,
                },
                bones: rig.bones,
            },
        );
        for ik in rig.ik_tracks {
            let mut keyframes = Vec::with_capacity(ik.keyframes.len());
            for k in ik.keyframes {
                if !matches!(k.interpolation.as_str(), "LINEAR" | "CONSTANT" | "BEZIER") {
                    return Err("unsupported IK interpolation".into());
                }
                keyframes.push(Keyframe {
                    frame: k.frame,
                    value: k.value,
                    easing: Easing::from_name(&k.interpolation),
                });
            }
            scene.animations.push(AnimTrack {
                target_id: rig_id.clone(),
                channel: AnimChannel::IkTarget {
                    tip_bone: ik.tip_bone,
                    chain: ik.chain_count,
                },
                keyframes,
            });
        }
    }
    for obj in description.objects {
        let transform = Transform {
            translation: obj.location,
            rotation_deg: degrees(obj.rotation),
            scale: obj.scale,
        };
        match obj.kind.as_str() {
            "MESH" | "EMPTY" => {
                let empty = obj.kind == "EMPTY";
                let id = obj.name;
                let m = obj.material.unwrap_or_default();
                let material_id = m.name.clone();
                if !empty {
                    let mesh = build_mesh(obj.geometry, 0)?;
                    scene.materials.insert(material_id.clone(), m);
                    scene.meshes.insert(id.clone(), mesh);
                }
                scene.objects.insert(
                    id.clone(),
                    SceneObject {
                        id: id.clone(),
                        mesh_id: if empty { String::new() } else { id.clone() },
                        material_id: if empty { String::new() } else { material_id },
                        transform,
                        parent: obj.parent,
                        rig_attach: obj.rig_attach,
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
                    scene.animations.push(animation_track(&id, channel, keys)?);
                }
            }
            "CAMERA" => {
                if include_cameras {
                    let near = num(&obj.data, "clip_start")?;
                    let far = num(&obj.data, "clip_end")?;
                    if aspect < 1.0 || near <= 0.0 || far <= near {
                        return Err("unsupported source camera projection".into());
                    }
                    camera_specs.insert(obj.name.clone(), [aspect, near, far]);
                }
                if obj.data["type"] != "PERSP" {
                    return Err("orthographic/panoramic camera".into());
                }
                let dof = &obj.data["dof"];
                let (dof_fstop, dof_focus_dist) = if dof["use_dof"].as_bool().ok_or("missing camera DOF state")? {
                    (Some(num(dof, "aperture_fstop")?), Some(num(dof, "focus_distance")?))
                } else {
                    (None, None)
                };
                let d = direction(obj.rotation, [0., 0., -1.]);
                let up = direction(obj.rotation, [0., 1., 0.]);
                let sampled = obj.camera_samples.first();
                let camera = Camera {
                    id: obj.name,
                    position: sampled.map(|s| s.position).unwrap_or(obj.location),
                    target: sampled
                        .map(|s| s.target)
                        .unwrap_or_else(|| std::array::from_fn(|i| obj.location[i] + d[i])),
                    up: if sampled.is_some() { [0.0, 0.0, 1.0] } else { up },
                    lens_mm: num(&obj.data, "lens")?,
                    sensor_width_mm: num(&obj.data, "sensor_width")?,
                    dof_fstop,
                    dof_focus_dist,
                    auto_frame: None,
                    up_keys: if obj.camera_samples.iter().any(|s| s.rolled) {
                        obj.camera_samples
                            .iter()
                            .map(|s| {
                                Ok(Keyframe {
                                    frame: s.frame,
                                    value: s.up.ok_or("camera sample without up")?,
                                    easing: Easing::Linear,
                                })
                            })
                            .collect::<Result<_, String>>()?
                    } else {
                        Vec::new()
                    },
                };
                // Keep sparse data keys separate from the integer-frame pose bake.
                // Each linked camera object owns a target ID, even with shared data.
                for (path, keys) in obj.tracks {
                    let channel = match path.as_str() {
                        "lens" => AnimChannel::CameraLens,
                        "dof.focus_distance" if dof_fstop.is_some() => AnimChannel::CameraFocus,
                        "dof.aperture_fstop" if dof_fstop.is_some() => AnimChannel::CameraFstop,
                        _ => return Err(format!("unsupported camera data channel '{path}'")),
                    };
                    scene.animations.push(animation_track(&camera.id, channel, keys)?);
                }
                if !obj.camera_samples.is_empty() {
                    for channel in [AnimChannel::CameraPos, AnimChannel::CameraTarget] {
                        let keyframes = obj
                            .camera_samples
                            .iter()
                            .map(|s| Keyframe {
                                frame: s.frame,
                                value: if channel == AnimChannel::CameraPos {
                                    s.position
                                } else {
                                    s.target
                                },
                                easing: Easing::Linear,
                            })
                            .collect();
                        scene.animations.push(AnimTrack {
                            target_id: camera.id.clone(),
                            channel,
                            keyframes,
                        });
                    }
                }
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
    if include_cameras {
        args.push("--glb-camera-specs".into());
        args.push(serde_json::to_string(&camera_specs).map_err(|e| e.to_string())?);
    }
    Ok((scene, args))
}
#[cfg(test)]
fn capture(src: &str) -> Result<(Scene, Vec<String>), String> {
    capture_full(src).map(|(scene, args, _)| (scene, args))
}
/// Scene, kernel arguments, and per-output reasons the native scene would not
/// match Blender for a default glTF export or a render/.blend requested on the CLI.
type Captured = (Scene, Vec<String>, [Option<String>; 2]);
const COMPAT_SOURCE: &str = include_str!("../../../neoblender_bridge/compat.py");
const COMPAT_BOOTSTRAP: &str = "import sys,io\nd=sys.stdin.buffer.read()\nn=int(d[:20])\n\
sys.stdin=io.TextIOWrapper(io.BytesIO(d[20+n:]),encoding='utf-8')\n\
exec(compile(d[20:20+n].decode('utf-8'),'compat.py','exec'),{'__name__':'__main__'})\n";
/// stdin for `COMPAT_BOOTSTRAP`: 20-digit length of compat.py, compat.py, then the user script.
fn compat_payload(src: &str) -> Vec<u8> {
    let mut v = format!("{:020}", COMPAT_SOURCE.len()).into_bytes();
    v.extend_from_slice(COMPAT_SOURCE.as_bytes());
    v.extend_from_slice(src.as_bytes());
    v
}
fn capture_full(src: &str) -> Result<Captured, String> {
    let mut child = Command::new(std::env::var("NEOBLENDER_PYTHON").unwrap_or_else(|_| "python3".into()))
        // compat.py (>128 KiB) exceeds Linux's per-argument limit (MAX_ARG_STRLEN) as a `-c` argument, so a
        // small bootstrap reads it from stdin, followed by the user script, which compat.py reads as stdin.
        .args(["-I", "-S", "-c", COMPAT_BOOTSTRAP])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .map_err(|e| e.to_string())?;
    child
        .stdin
        .take()
        .ok_or("python stdin")?
        .write_all(&compat_payload(src))
        .map_err(|e| e.to_string())?;
    let output = child.wait_with_output().map_err(|e| e.to_string())?;
    let v: Value = serde_json::from_slice(&output.stdout).map_err(|e| format!("compat process: {e}"))?;
    if v["ok"] != true {
        return Err(v["reason"].as_str().unwrap_or("unsupported script").to_owned());
    }
    let description: Description = serde_json::from_value(v["description"].clone()).map_err(|e| e.to_string())?;
    let reasons = [
        description.default_glb_unsupported.clone(),
        description.default_render_unsupported.clone(),
    ];
    let (scene, args) = native(description)?;
    Ok((scene, args, reasons))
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
    if native_only && blender_only {
        return Err("--native-only and --blender-only are mutually exclusive; choose one engine".into());
    }
    let is_glb = |p: &str| Path::new(p).extension().and_then(|x| x.to_str()) == Some("glb");
    let default_glb_out = extra
        .windows(2)
        .any(|w| matches!(w[0].as_str(), "--out" | "-o") && is_glb(&w[1]));
    let render_out = extra.windows(2).any(|w| {
        matches!(
            w[0].as_str(),
            "--render"
                | "--studio"
                | "--filmstrip"
                | "--pathtrace"
                | "--pt"
                | "--blend"
                | "--cycles"
                | "--eevee"
                | "--draw"
                | "--svg"
                | "--mp4"
        ) || (matches!(w[0].as_str(), "--out" | "-o") && !is_glb(&w[1]))
    });
    let blend_out = extra.windows(2).any(|w| {
        w[0] == "--blend" || (matches!(w[0].as_str(), "--out" | "-o") && w[1].to_ascii_lowercase().ends_with(".blend"))
    });
    let result = if blender_only {
        Err("Blender explicitly requested".into())
    } else {
        capture_full(&src).and_then(|(scene, args, [glb, render])| match (glb, render) {
            // `--out x.glb` stands for bpy.ops.export_scene.gltf with default options.
            (Some(reason), _) if default_glb_out => Err(format!("Unsupported: {reason}")),
            (_, Some(reason)) if render_out => Err(format!("Unsupported: {reason}")),
            // Native .blend compilation keeps the camera's eye/target, not a sampled roll,
            // and rebuilds plain Principled materials (no captured node graphs).
            _ if blend_out && scene.cameras.iter().any(|c| !c.up_keys.is_empty()) => {
                Err("Unsupported: .blend export of a rolling camera".into())
            }
            _ if blend_out && scene.materials.values().any(|m| m.graph.is_some()) => {
                Err("Unsupported: .blend export of a node-graph material".into())
            }
            _ => Ok((scene, args)),
        })
    };
    match result {
        Ok((scene, mut render_args)) => {
            eprintln!("BPY: native NeoBlender kernel");
            super::report_field("bpy_engine", serde_json::json!("native"));
            if check_native {
                if ir.is_some() || !extra.is_empty() {
                    return Err("--check-native cannot be combined with output flags".into());
                }
                super::report_field("native_check", serde_json::json!({"objects":scene.objects.len()}));
                if !super::json_mode() {
                    println!("BPY: native scene check passed ({} objects)", scene.objects.len());
                }
                return Ok(());
            }
            render_args.push("--mesh-only-glb".into());
            render_args.extend(extra);
            super::destinations::scene(Some(script), &render_args, ir.as_deref())?;
            if let Some(path) = ir {
                super::movie_plan(&scene.timeline, &render_args)?;
                std::fs::write(&path, serde_json::to_vec(&scene).map_err(|e| e.to_string())?)
                    .map_err(|e| e.to_string())?;
                super::artifact(Path::new(&path), "ir", serde_json::json!({}));
            }
            super::cmd_eval_scene(&render_args, Some(scene))
        }
        Err(reason) => {
            if native_only || ir.is_some() {
                return Err(format!("native bpy unsupported: {reason}"));
            }
            if extra.iter().any(|arg| arg == "--contact-shadow") {
                return Err("--contact-shadow requires native scene capture".into());
            }
            if extra.iter().any(|arg| arg == "--transparent") {
                return Err(
                    "--transparent requires native scene capture and is unavailable in the Blender fallback".into(),
                );
            }
            if extra.iter().any(|arg| arg == "--glass-samples") {
                return Err(
                    "--glass-samples requires native scene capture and is unavailable in the Blender fallback".into(),
                );
            }
            if extra.iter().any(|arg| arg == "--mp4-range") {
                return Err(
                    "--mp4-range requires native scene capture and is unavailable in the Blender fallback".into(),
                );
            }
            super::destinations::scene(Some(script), &extra, None)?;
            eprintln!("BPY: resident Blender fallback ({reason})");
            super::report_field("bpy_engine", serde_json::json!("blender"));
            super::report_field("fallback_reason", serde_json::json!(reason));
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
            if super::json_mode() {
                super::report_field("bpy_stdout", serde_json::json!(out));
            } else {
                print!("{out}");
            }
            for pair in extra.windows(2) {
                if pair[0] == "--out" || pair[0] == "--blend" {
                    super::artifact(Path::new(&pair[1]), "export", serde_json::json!({}));
                }
            }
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
                super::artifact(
                    Path::new(p),
                    "cycles",
                    serde_json::json!({"width":width,"height":height,"requested_spp":samples}),
                );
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
                super::artifact(
                    Path::new(p),
                    "mp4",
                    serde_json::json!({"width":width,"height":height,"requested_spp":samples}),
                );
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
    fn radial_gear_disconnected_coplanar_union() {
        let source = r#"import bpy
import bmesh
import math
from mathutils import Matrix

# Clear the default scene
for ob in list(bpy.data.objects):
    bpy.data.objects.remove(ob, do_unlink=True)

T = 0.12  # thickness

# Disc
bpy.ops.mesh.primitive_cylinder_add(vertices=128, radius=0.5, depth=T, location=(0, 0, T / 2))
gear = bpy.context.active_object
gear.name = "SpurGearBlank"

# Teeth: one object containing 12 boxes
bm = bmesh.new()
r_center = 0.47 + 0.14 / 2
for i in range(12):
    a = math.radians(30 * i)
    mat = (Matrix.Rotation(a, 4, 'Z') @
           Matrix.Translation((r_center, 0, T / 2)) @
           Matrix.Diagonal((0.14, 0.10, T, 1.0)))
    bmesh.ops.create_cube(bm, size=1.0, matrix=mat)
teeth_me = bpy.data.meshes.new("Teeth")
bm.to_mesh(teeth_me)
bm.free()
teeth = bpy.data.objects.new("Teeth", teeth_me)
bpy.context.collection.objects.link(teeth)

# Hole cutter
bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=0.12, depth=T * 3, location=(0, 0, T / 2))
hole = bpy.context.active_object
hole.name = "HoleCutter"

# Booleans
bpy.context.view_layer.objects.active = gear
for o in bpy.context.selected_objects:
    o.select_set(False)
gear.select_set(True)

m1 = gear.modifiers.new("Union", 'BOOLEAN')
m1.operation = 'UNION'
m1.solver = 'EXACT'
m1.object = teeth
bpy.ops.object.modifier_apply(modifier=m1.name)

m2 = gear.modifiers.new("Hole", 'BOOLEAN')
m2.operation = 'DIFFERENCE'
m2.solver = 'EXACT'
m2.object = hole
bpy.ops.object.modifier_apply(modifier=m2.name)

bpy.data.objects.remove(teeth, do_unlink=True)
bpy.data.objects.remove(hole, do_unlink=True)

# Steel material
mat = bpy.data.materials.new("Steel")
bsdf = mat.node_tree.nodes.get("Principled BSDF")
bsdf.inputs["Base Color"].default_value = (0.56, 0.57, 0.58, 1.0)
bsdf.inputs["Metallic"].default_value = 1.0
bsdf.inputs["Roughness"].default_value = 0.3
gear.data.materials.clear()
gear.data.materials.append(mat)

bpy.ops.export_scene.gltf(filepath="output.glb", export_format='GLB', export_apply=True)
"#;
        let (scene, _) = capture(source).unwrap();
        let mesh = scene.meshes.values().next().unwrap();
        assert!(mesh.is_watertight());
        assert_eq!(mesh.topology_stats().boundary_edges, 0);
    }
    #[test]
    fn rebuilt_principled_material_preserves_opaque_specular_level() {
        let script = r#"import bpy
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_cube_add()
m=bpy.data.materials.new('rebuilt')
m.use_nodes=True
n=m.node_tree.nodes
n.clear()
p=n.new(type='ShaderNodeBsdfPrincipled')
o=n.new('ShaderNodeOutputMaterial')
m.node_tree.links.new(p.outputs[0],o.inputs['Surface'])
p.inputs['Base Color'].default_value=(.2,.3,.4,1)
p.inputs['Roughness'].default_value=.85
p.inputs['Specular IOR Level'].default_value=.35
bpy.context.object.data.materials.append(m)
"#;
        let (scene, _) = capture(script).unwrap();
        let m = &scene.materials["rebuilt"];
        assert_eq!(m.base_color, [0.2, 0.3, 0.4]);
        assert!((m.roughness - 0.85).abs() < 1e-6);
        assert!((((m.ior - 1.) / (m.ior + 1.)).powi(2) - 0.028).abs() < 1e-6);
        let disconnected = script.replace("m.node_tree.links.new(p.outputs[0],o.inputs['Surface'])", "");
        assert!(capture(&disconnected).is_err());
        let transmission = script.replace(
            "p.inputs['Specular IOR Level']",
            "p.inputs['Transmission Weight'].default_value=1\np.inputs['Specular IOR Level']",
        );
        assert!(capture(&transmission).is_err());
        let indexed = script.replace("p.inputs['Specular IOR Level']", "p.inputs[5]");
        assert!(capture(&indexed).is_err());
    }
    #[test]
    fn camera_samples_keep_animation_and_opt_in_projection() {
        let script = r#"import bpy, math
from mathutils import Vector
from bpy_extras.anim_utils import action_get_channelbag_for_slot
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_cube_add()
bpy.ops.object.camera_add()
cam=bpy.context.object
cam.rotation_mode='QUATERNION'
scene=bpy.context.scene
scene.frame_start=0
scene.frame_end=2
scene.render.resolution_x=1920
scene.render.resolution_y=1080
for f in range(3):
    cam.location=(3*math.cos(f*0.7),3*math.sin(f*0.7),2)
    cam.rotation_quaternion=(-cam.location).to_track_quat('-Z','Y')
    cam.keyframe_insert(data_path='location',frame=f)
    cam.keyframe_insert(data_path='rotation_quaternion',frame=f)
for curve in action_get_channelbag_for_slot(cam.animation_data.action,cam.animation_data.action_slot).fcurves:
    for p in curve.keyframe_points:p.interpolation='LINEAR'
bpy.ops.export_scene.gltf(filepath='camera.glb',export_format='GLB',export_cameras=True)
"#;
        let (scene, args) = capture(script).unwrap();
        assert_eq!(scene.animations.len(), 2);
        assert_eq!(scene.cameras[0].up, [0.0, 0.0, 1.0]);
        let ev = evaluate_frame(&scene, 2.0);
        assert!((ev.camera_pos[0] - 3.0 * 1.4f64.cos()).abs() < 1e-9);
        assert!(args.iter().any(|a| a == "--include-cameras-glb"));
        let i = args.iter().position(|a| a == "--glb-camera-specs").unwrap();
        let specs: serde_json::Value = serde_json::from_str(&args[i + 1]).unwrap();
        assert!((specs["Camera"][0].as_f64().unwrap() - 16.0 / 9.0).abs() < 1e-12);
    }

    #[test]
    fn camera_optics_follow_the_dolly_without_baking_sparse_data_keys() {
        let src = include_str!("../../../examples/10_bpy_focus_pull.py");
        let export = "bpy.ops.export_scene.gltf(filepath='pull.glb', export_cameras=True)";
        let (scene, args) = capture(&format!("{src}\n{export}")).unwrap();
        assert!(args.iter().any(|v| v == "--include-cameras-glb"));
        assert_eq!(scene.animations.len(), 5);
        for t in &scene.animations {
            assert_eq!(t.target_id, "Dolly");
            if matches!(t.channel, AnimChannel::CameraPos | AnimChannel::CameraTarget) {
                assert_eq!(t.keyframes.len(), 49);
            } else {
                assert_eq!(t.keyframes.len(), 2);
                assert!(matches!(t.keyframes[0].easing, Easing::Bezier { .. }));
            }
        }
        // Two auto-clamped keys give smoothstep, including subframes.
        for frame in [1., 13., 18.5, 25., 49.] {
            let u = (frame - 1.) / 48.;
            let t = u * u * (3. - 2. * u);
            let ev = evaluate_frame(&scene, frame);
            let cam = camera_at(&scene, &ev, None).unwrap();
            assert!((cam.lens_mm - (42. + 16. * t)).abs() < 1e-9);
            assert!((cam.dof_focus_dist.unwrap() - (1.5 + 0.4 * t)).abs() < 1e-9);
            assert!((cam.dof_fstop.unwrap() - (1.4 + 1.8 * t)).abs() < 1e-9);
            if frame.fract() == 0. {
                assert!((cam.position[1] - (-1.5 + 0.5 * t)).abs() < 1e-9);
            }
        }
        let glb = neoblender_export::glb::export_glb_bytes(&scene).unwrap();
        let n = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
        let json: Value = serde_json::from_slice(&glb[20..20 + n]).unwrap();
        let optics = &json["cameras"][0]["extras"]["neoblenderOptics"];
        assert_eq!(optics["lensMm"], 42.);
        assert_eq!(optics["focusDistance"], 1.5);
        assert_eq!(optics["fstop"], 1.4);
        let tracks = optics["tracks"].as_array().unwrap();
        assert_eq!(tracks.len(), 3);
        for kind in ["camera_lens", "camera_focus", "camera_fstop"] {
            assert!(tracks.iter().any(|t| t["channel"]["kind"] == kind));
        }
    }

    #[test]
    fn camera_optics_resolve_shared_data_by_object_and_respect_action_slots() {
        let src = r#"import bpy
from bpy_extras import anim_utils
scene=bpy.context.scene
main=scene.camera.data
assert not main.dof.use_dof and main.animation_data is None
main.dof.focus_distance=4
main.lens=28
main.keyframe_insert('lens',frame=1)
main.lens=44
main.keyframe_insert('lens',frame=9)
assert scene.camera.animation_data is None
data=bpy.data.cameras.new('Glass')
for name in ('Side','Hero'):
    obj=bpy.data.objects.new(name,data)
    scene.collection.objects.link(obj)
scene.camera=obj
data.dof.use_dof=True
assert data.dof.focus_distance==10 and data.dof.aperture_fstop==2.8
bpy.context.preferences.edit.keyframe_new_interpolation_type='LINEAR'
data.keyframe_insert('lens')
data.dof.keyframe_insert(data_path='focus_distance',frame=1)
data.dof.focus_distance=6
data.keyframe_insert('dof.focus_distance',frame=9)
for frame,lens in [(9.5,86),(5.5,65),(5.5,68)]:
    data.lens=lens
    data.keyframe_insert(data_path='lens',frame=frame)
ad=data.animation_data
assert obj.animation_data is None and ad.action is not main.animation_data.action
for fc in anim_utils.action_get_channelbag_for_slot(ad.action,ad.action_slot).fcurves:
    if fc.data_path=='dof.focus_distance':
        for p in fc.keyframe_points:p.interpolation='CONSTANT'
scene.frame_set(4)
assert data.lens==62 and data.dof.focus_distance==10
"#;
        let (scene, _) = capture(src).unwrap();
        assert_eq!(scene.animations.len(), 5);
        assert_eq!(scene.active_camera().id, "Hero");
        for (f, lens, focus) in [
            (0., 50., 10.),
            (4., 62., 10.),
            (5.5, 68., 10.),
            (9., 83.75, 6.),
            (12., 86., 6.),
        ] {
            let ev = evaluate_frame(&scene, f);
            for name in [None, Some("Side")] {
                let cam = camera_at(&scene, &ev, name).unwrap();
                assert_eq!(cam.lens_mm, lens);
                assert_eq!(cam.dof_focus_dist, Some(focus));
                assert_eq!(cam.dof_fstop, Some(2.8));
            }
            let main = camera_at(&scene, &ev, Some("Camera")).unwrap();
            assert!(main.dof_focus_dist.is_none() && main.dof_fstop.is_none());
            if f == 9. {
                assert_eq!(main.lens_mm, 44.);
            }
        }
    }

    #[test]
    fn camera_optics_reject_ambiguous_or_lossy_capture() {
        let setup = "import bpy\nfrom bpy_extras import anim_utils\nc=bpy.context.scene.camera.data\n";
        for (script, reason) in [
            ("c.lens=float('nan')", "invalid camera lens"),
            ("c.dof.focus_distance=0", "invalid camera dof.focus_distance"),
            ("c.dof.aperture_fstop=.05", "invalid camera dof.aperture_fstop"),
            ("c.dof.focus_object=bpy.context.object", "dof.focus_object"),
            ("c.keyframe_insert('dof.use_dof',frame=1)", "camera data keyframe channel"),
            ("c.keyframe_insert('lens',index=1,frame=1)", "scalar keyframe"),
            ("c.keyframe_insert('lens',frame=float('inf'))", "invalid camera key time"),
            ("c.keyframe_insert('focus_distance')", "camera data keyframe channel"),
            ("c.keyframe_insert('dof.aperture_fstop',frame=1)", "dof.use_dof=True"),
            ("for f in range(3):c.keyframe_insert('lens',frame=f)", "multi-key Bezier"),
            ("c.keyframe_insert('lens')\na=c.animation_data\nanim_utils.action_get_channelbag_for_slot(a.action,a.action_slot).fcurves[0].extrapolation='LINEAR'", "extrapolation"),
            ("c.keyframe_insert('lens')\na=c.animation_data\nanim_utils.action_get_channelbag_for_slot(a.action,a.action_slot).fcurves[0].keyframe_points[0].interpolation='ELASTIC'", "interpolation"),
            ("c.keyframe_insert('lens')\nbpy.ops.export_scene.gltf(filepath='a.glb',export_cameras=True,export_animations=False)", "animation export disabled"),
            ("bpy.ops.export_scene.gltf(filepath='a.glb',export_cameras=True)\nc.keyframe_insert('lens')", "scene changed after deferred export"),
            ("try:c.keyframe_insert('clip_start')\nexcept Exception:pass", "caught by the script"),
        ] {
            let err = capture(&format!("{setup}{script}")).unwrap_err();
            assert!(err.contains(reason), "{script} -> {err}");
        }
    }

    #[test]
    fn static_track_to_constraint_bakes_camera_rotation() {
        let script = r#"import bpy
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_cube_add()
cam = bpy.data.objects.new('camera', bpy.data.cameras.new('camera'))
cam.location=(3,-4,2)
tgt=bpy.data.objects.new('target',None)
tgt.location=(0,0,0.5)
bpy.context.collection.objects.link(tgt)
bpy.context.collection.objects.link(cam)
cam.constraints.new('TRACK_TO').target=tgt
bpy.context.scene.camera=cam
"#;
        let (s, _) = capture(script).unwrap();
        let c = &s.cameras[0];
        let expected = (Vec3::new(0., 0., 0.5) - Vec3::from_array(c.position)).normalized();
        let actual = (Vec3::from_array(c.target) - Vec3::from_array(c.position)).normalized();
        assert!((actual - expected).length() < 1e-9);
        assert_eq!(s.objects.len(), 1);
    }
    #[test]
    fn cursor_empty_and_angle_smoothing() {
        let source = r#"import bpy, math
bpy.ops.wm.read_factory_settings(use_empty=True)
scene=bpy.context.scene
scene.cursor.location=(1,2,3)
bpy.ops.mesh.primitive_cube_add(size=2)
o=bpy.context.object
scene.cursor.location=(0,0,0)
bpy.ops.object.origin_set(type='ORIGIN_CURSOR')
bpy.ops.object.shade_smooth_by_angle(angle=math.pi/6)
bpy.ops.object.empty_add()
anchor=bpy.context.object
anchor.name='Anchor'
o.parent=anchor
bpy.context.preferences.edit.keyframe_new_interpolation_type='LINEAR'
"#;
        let (s, _) = capture(source).unwrap();
        assert_eq!(s.objects.len(), 2);
        assert!(s.objects["Anchor"].mesh_id.is_empty());
        assert_eq!(s.objects["Cube"].parent.as_deref(), Some("Anchor"));
        let m = &s.meshes["Cube"];
        assert_eq!(m.aabb().min.to_array(), [0., 1., 2.]);
        assert_eq!(m.aabb().max.to_array(), [2., 3., 4.]);
    }

    #[test]
    fn min_twist_poly_curve_conversion() {
        let source = r#"import bpy
bpy.ops.wm.read_factory_settings(use_empty=True)
c=bpy.data.curves.new('pipe','CURVE')
c.dimensions='3D'
c.bevel_depth=.03
c.bevel_resolution=4
c.use_fill_caps=True
s=c.splines.new('POLY')
s.points.add(3)
for p,v in zip(s.points,[(0,0,.06),(1,0,.06),(1,.8,.06),(1,.8,.8)]):
    p.co=(*v,1.)
o=bpy.data.objects.new('pipe',c)
bpy.context.collection.objects.link(o)
bpy.context.view_layer.objects.active=o
o.select_set(True)
bpy.ops.object.convert(target='MESH')
"#;
        let (s, _) = capture(source).unwrap();
        let m = &s.meshes["pipe"];
        assert_eq!(m.positions.len(), 72);
        assert_eq!(m.indices.len(), 92);
        assert!((m.aabb().max.z - 0.8).abs() < 1e-9);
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
    fn primitives_follow_blender_vertex_layout() {
        // Positions dumped from Blender 5.3 (vertices=6 cone, 8-gon cylinder).
        let (v, f) = blender_cone(1.0, 0.0, 2.0, 6).unwrap();
        assert!((v[1][0] - 0.866025).abs() < 1e-6 && (v[1][1] - 0.5).abs() < 1e-9 && v[6] == [0., 0., 1.]);
        assert_eq!(f.len(), 7);
        let (v, f) = blender_cone(1.0, 1.0, 2.0, 8).unwrap();
        assert_eq!(
            (v[0], v[1], v[4]),
            ([0., 1., -1.], [0., 1., 1.], [1., 6.123233995736766e-17, -1.])
        );
        assert_eq!(f.len(), 10);
        for (kind, p) in [
            ("cylinder", vec![0.5, 2.0, 6.0]),
            ("cone", vec![1.0, 0.0, 2.0, 5.0]),
            ("cone", vec![0.0, 1.0, 2.0, 7.0]),
            ("cone", vec![1.0, 0.4, 2.0, 9.0]),
            ("sphere", vec![1.0, 6.0, 3.0]),
        ] {
            let m = primitive(kind, &p).unwrap();
            assert!(m.is_watertight(), "{kind} {p:?}");
            assert!(m.signed_volume() > 0.0, "{kind} {p:?} winding");
        }
        // N-gon caps: no centre vertex, so smooth caps shade like Blender's.
        let m = primitive("cylinder", &[1.0, 2.0, 32.0]).unwrap();
        assert_eq!(m.positions.len(), 64);
        assert!((m.signed_volume() - 2.0 * 32.0 / 2.0 * (std::f64::consts::TAU / 32.0).sin()).abs() < 1e-9);
    }

    #[test]
    fn orbiting_downward_camera_samples_its_roll() {
        // Camera parented to a spinning empty, looking straight down: position/target
        // alone cannot hold the pose, so the per-frame up vector is sampled too.
        let source = r#"import bpy, math
from bpy_extras import anim_utils
bpy.ops.wm.read_factory_settings(use_empty=True)
scene=bpy.context.scene
scene.frame_start, scene.frame_end = 0, 96
pivot=bpy.data.objects.new('pivot', None)
scene.collection.objects.link(pivot)
cam=bpy.data.objects.new('cam', bpy.data.cameras.new('cam'))
scene.collection.objects.link(cam)
cam.parent=pivot
cam.location=(4,0,1.5)
scene.camera=cam
pivot.keyframe_insert('rotation_euler', index=2, frame=0)
pivot.rotation_euler=(0,0,2*math.pi)
pivot.keyframe_insert('rotation_euler', index=2, frame=96)
ad=pivot.animation_data
for fc in anim_utils.action_get_channelbag_for_slot(ad.action, ad.action_slot).fcurves:
    for k in fc.keyframe_points:k.interpolation='LINEAR'
scene.frame_set(0)
bpy.ops.export_scene.gltf(filepath='o.glb', export_format='GLB'EXTRA)
"#;
        let (scene, _) = capture(&source.replace("EXTRA", "")).unwrap();
        let cam = scene.active_camera();
        assert_eq!(cam.up_keys.len(), 97);
        // A quarter turn later the camera's up (local +Y) points along world -X.
        let up = cam.up_at(24.0);
        assert!((up[0] + 1.0).abs() < 1e-6 && up[1].abs() < 1e-6, "{up:?}");
        let ev = evaluate_frame(&scene, 24.0);
        assert!((ev.camera_pos[1] - 4.0).abs() < 1e-6 && (ev.camera_target[2] - 0.5).abs() < 1e-6);
        // glTF camera export and .blend compile have no sampled-roll representation.
        assert!(capture(&source.replace("EXTRA", ", export_cameras=True"))
            .unwrap_err()
            .contains("rolling camera"));
    }

    #[test]
    fn boolean_apply_gives_blender_material_slots() {
        // Verified in Blender 5.3: an EXACT Boolean leaves a slotless target with one
        // empty slot, so an appended material lands in slot 1 and no face uses it.
        let source = r#"import bpy
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_cube_add(size=1)
plate=bpy.context.object
bpy.ops.mesh.primitive_cylinder_add(radius=.2,depth=2)
cut=bpy.context.object
mod=plate.modifiers.new('cut','BOOLEAN')
mod.object=cut
bpy.context.view_layer.objects.active=plate
bpy.ops.object.modifier_apply(modifier=mod.name)
bpy.data.objects.remove(cut,do_unlink=True)
mat=bpy.data.materials.new('Steel')
mat.node_tree.nodes['Principled BSDF'].inputs['Metallic'].default_value=1.0
CLEAR
plate.data.materials.append(mat)
"#;
        let (scene, _) = capture(&source.replace("CLEAR", "")).unwrap();
        assert_eq!(scene.objects["Cube"].material_id, "default");
        let (scene, _) = capture(&source.replace("CLEAR", "plate.data.materials.clear()")).unwrap();
        assert_eq!(scene.objects["Cube"].material_id, "Steel");
        assert_eq!(scene.materials["Steel"].metallic, 1.0);
    }

    #[test]
    fn blender5_material_world_and_action_api() {
        // use_nodes is a deprecated no-op: the node values render and export.
        let source = r#"import bpy
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_cube_add()
m=bpy.data.materials.new('Clay')
m.use_nodes=False
m.diffuse_color=(1,0,0,1)
m.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value=(0,0,1,1)
m.node_tree.nodes['Principled BSDF'].inputs['Emission Strength'].default_value=2.0
bpy.context.object.data.materials.append(m)
assert bpy.context.scene.world is None
w=bpy.data.worlds.new('World')
w.node_tree.nodes['Background'].inputs[0].default_value=(0.2,0.3,0.4,1)
bpy.context.scene.world=w
"#;
        let (scene, _) = capture(source).unwrap();
        let mat = &scene.materials["Clay"];
        assert_eq!(mat.base_color, [0., 0., 1.]);
        // 5.x Principled Emission Color defaults to white.
        assert_eq!((mat.emission, mat.emission_strength), ([1., 1., 1.], 2.));
        assert_eq!(scene.environment.bg_color, [0.2, 0.3, 0.4]);
        // Action.fcurves was removed in Blender 5.0.
        let legacy = "import bpy\nbpy.ops.wm.read_factory_settings(use_empty=True)\nbpy.ops.mesh.primitive_cube_add()\no=bpy.context.object\no.keyframe_insert('location',frame=1)\nprint(o.animation_data.action.fcurves)";
        assert!(capture(legacy).unwrap_err().contains("fcurves"));
        // An unsupported call hidden in the script's own try/except is still a fallback.
        let caught = "import bpy\nbpy.ops.wm.read_factory_settings(use_empty=True)\nbpy.ops.mesh.primitive_cube_add()\ntry:\n    bpy.context.object.data.set_sharp_from_angle(angle=0.5)\nexcept Exception:\n    pass";
        assert!(capture(caught).unwrap_err().contains("caught by the script"));
        // Unmapped Principled inputs exist (no KeyError) but a non-default value falls back.
        let sheen = source.replace(
            "m.use_nodes=False",
            "m.node_tree.nodes['Principled BSDF'].inputs['Sheen Weight'].default_value=0.6",
        );
        assert!(capture(&sheen).unwrap_err().contains("Principled input Sheen Weight"));
        // Anisotropy with Blender's default tangent is native; rotation is not mapped.
        let aniso = source.replace(
            "m.use_nodes=False",
            "m.node_tree.nodes['Principled BSDF'].inputs['Anisotropic'].default_value=0.6",
        );
        assert_eq!(capture(&aniso).unwrap().0.materials["Clay"].anisotropic, 0.6);
        let rotated = aniso.replace(
            "m.diffuse_color",
            "m.node_tree.nodes['Principled BSDF'].inputs['Anisotropic Rotation'].default_value=0.25\nm.diffuse_color",
        );
        assert!(capture(&rotated).unwrap_err().contains("Anisotropic Rotation"));
    }

    #[test]
    fn factory_startup_scene_and_collections() {
        // No reset: Blender keeps its factory Cube/Camera/Light in "Collection".
        let source = r#"import bpy
bpy.ops.mesh.primitive_cube_add(size=1,location=(0,0,3))
assert bpy.context.object.name=='Cube.001'
assert bpy.context.collection.name=='Collection'
bpy.context.scene.collection.objects.link(bpy.context.object)
bpy.context.collection.objects.unlink(bpy.context.object)
assert bpy.data.materials.new('Material').name=='Material.001'
"#;
        let (scene, _) = capture(source).unwrap();
        assert_eq!(scene.objects.len(), 2);
        assert_eq!(scene.objects["Cube"].material_id, "Material");
        assert_eq!(scene.materials["Material"].base_color, [0.8, 0.8, 0.8]);
        let cam = scene.active_camera();
        assert_eq!((cam.id.as_str(), cam.lens_mm), ("Camera", 50.));
        assert!(matches!(scene.lights[0].kind, LightKind::Point { radius, .. } if (radius - 0.1).abs() < 1e-9));
        assert_eq!(scene.lights[0].energy, 1000.);
        assert!((scene.environment.bg_color[0] - 0.050876).abs() < 1e-5);
        // Blender: linking an object twice into one collection is a RuntimeError.
        let twice = source.replace(
            "bpy.context.collection.objects.unlink",
            "bpy.context.scene.collection.objects.link",
        );
        assert!(capture(&twice).unwrap_err().contains("already linked"));
        // Removing object data deletes its users; batch_remove/user_clear are supported.
        let removal = "import bpy\nfor b in list(bpy.data.meshes)+list(bpy.data.lights):\n    b.user_clear()\n    bpy.data.batch_remove([b])";
        let (scene, _) = capture(removal).unwrap();
        assert!(scene.objects.is_empty() && scene.lights.is_empty() && scene.cameras.len() == 1);
    }

    #[test]
    fn auto_smooth_modifier_follows_the_requested_output() {
        let source = r#"import bpy
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_cube_add()
bpy.ops.object.shade_auto_smooth(angle=0.6)
bpy.ops.export_scene.gltf(filepath='out.glb', export_format='GLB'EXTRA)
"#;
        // Default glTF export skips the Smooth by Angle modifier: smooth base mesh.
        let (scene, _) = capture(&source.replace("EXTRA", "")).unwrap();
        assert_eq!(scene.meshes["Cube"].smooth_angle_deg, 180.);
        let (_, _, [glb, render]) = capture_full(&source.replace("EXTRA", "")).unwrap();
        assert!(glb.is_none() && render.unwrap().contains("Smooth by Angle"));
        // export_apply evaluates it: edges sharper than 0.6 rad split.
        let (scene, _) = capture(&source.replace("EXTRA", ", export_apply=True")).unwrap();
        assert!((scene.meshes["Cube"].smooth_angle_deg - 0.6f64.to_degrees()).abs() < 1e-9);
    }

    #[test]
    fn unused_custom_node_material_is_not_evaluated() {
        // The node-graph material sits in slot 1 after a Boolean apply; no face uses it,
        // so Blender neither renders nor exports it. Moving it to slot 0 needs the graph.
        let source = r#"import bpy
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_cube_add(size=1)
plate=bpy.context.object
bpy.ops.mesh.primitive_cylinder_add(radius=.2,depth=2)
cut=bpy.context.object
mod=plate.modifiers.new('cut','BOOLEAN')
mod.object=cut
bpy.context.view_layer.objects.active=plate
bpy.ops.object.modifier_apply(modifier=mod.name)
bpy.data.objects.remove(cut,do_unlink=True)
mat=bpy.data.materials.new('Brushed')
nt=mat.node_tree
noise=nt.nodes.new('ShaderNodeTexNoise')
ramp=nt.nodes.new('ShaderNodeMapRange')
nt.links.new(noise.outputs['Fac'],ramp.inputs['Value'])
nt.links.new(ramp.outputs['Result'],nt.nodes['Principled BSDF'].inputs['Roughness'])
CLEAR
plate.data.materials.append(mat)
"#;
        let (scene, _) = capture(&source.replace("CLEAR", "")).unwrap();
        assert_eq!(scene.objects["Cube"].material_id, "default");
        let used = source.replace("CLEAR", "plate.data.materials.clear()");
        // Unlinked texture vector = Generated coordinates: not mapped natively.
        assert!(capture(&used).unwrap_err().contains("texture coordinates"));
        // TexCoord.Object -> Mapping -> Noise -> Map Range -> Roughness is evaluated natively.
        let mapped = used.replace(
            "CLEAR",
            "",
        ).replace(
            "nt.links.new(noise.outputs['Fac'],ramp.inputs['Value'])",
            "nt.links.new(noise.outputs['Fac'],ramp.inputs['Value'])\ntc=nt.nodes.new('ShaderNodeTexCoord')\nmp=nt.nodes.new('ShaderNodeMapping')\nmp.inputs['Scale'].default_value=(1,80,1)\nnt.links.new(tc.outputs['Object'],mp.inputs['Vector'])\nnt.links.new(mp.outputs['Vector'],noise.inputs['Vector'])\nramp.inputs['To Min'].default_value=0.25",
        );
        let (scene, _) = capture(&mapped).unwrap();
        let g = scene.materials["Brushed"].graph.as_ref().unwrap();
        assert_eq!((g.mapping_scale, g.noise_scale), ([1., 80., 1.], 5.));
        assert_eq!(g.roughness_map.unwrap().to_min, 0.25);
        // Blender's glTF cannot bake the graph: roughnessFactor stays at the glTF default.
        let glb = neoblender_export::export_glb_bytes(&scene).unwrap();
        let n = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
        let j: Value = serde_json::from_slice(&glb[20..20 + n]).unwrap();
        let m = j["materials"]
            .as_array()
            .unwrap()
            .iter()
            .find(|m| m["name"] == "Brushed")
            .unwrap();
        assert_eq!(m["pbrMetallicRoughness"]["roughnessFactor"], 1.0);
        let unknown = source.replace("'ShaderNodeMapRange'", "'ShaderNodeTexImage'");
        assert!(capture(&unknown).is_err());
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
    fn affine_bmesh_join_preserves_world_placement() {
        let source = r#"import bpy, bmesh
from mathutils import Matrix
bpy.ops.wm.read_factory_settings(use_empty=True)
mesh=bpy.data.meshes.new('M')
bm=bmesh.new()
bmesh.ops.create_cube(bm,size=2,matrix=Matrix.Translation((2,0,0)))
bm.to_mesh(mesh)
o=bpy.data.objects.new('first',mesh)
bpy.context.collection.objects.link(o)
o.location.x=4
bpy.ops.mesh.primitive_cube_add(size=2,location=(0,0,0))
target=bpy.context.object
o.select_set(True)
bpy.ops.object.join()
"#;
        let (scene, _) = capture(source).unwrap();
        assert_eq!(scene.objects.len(), 1);
        let mesh = scene.meshes.values().next().unwrap();
        assert_eq!(mesh.aabb().min.to_array(), [-1., -1., -1.]);
        assert_eq!(mesh.aabb().max.to_array(), [7., 1., 1.]);
        assert!((mesh.signed_volume() - 16.).abs() < 1e-9);
    }

    #[test]
    fn bmesh_extrusion_and_face_normals() {
        let source = r#"import bpy, bmesh
from mathutils import Vector
bpy.ops.wm.read_factory_settings(use_empty=True)
bm=bmesh.new()
vs=[bm.verts.new(v) for v in [(0,0,0),(2,0,0),(2,1,0),(0,1,0)]]
f=bm.faces.new(vs)
assert abs(f.normal.z-1)<1e-8
result=bmesh.ops.extrude_face_region(bm,geom=[f])
new=[v for v in result['geom'] if isinstance(v,bmesh.types.BMVert)]
bmesh.ops.translate(bm,verts=new,vec=Vector((0,0,3)))
bmesh.ops.recalc_face_normals(bm,faces=bm.faces[:])
mesh=bpy.data.meshes.new('M')
bm.to_mesh(mesh)
o=bpy.data.objects.new('extruded',mesh)
bpy.context.collection.objects.link(o)
"#;
        let (scene, _) = capture(source).unwrap();
        let mesh = scene.meshes.values().next().unwrap();
        assert!(mesh.is_watertight());
        assert!((mesh.signed_volume() - 6.).abs() < 1e-9);
    }

    #[test]
    fn frame_set_and_static_matrix_parenting() {
        let source = r#"import bpy
from mathutils import Matrix
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_cube_add()
parent=bpy.context.object
parent.name='Parent'
parent.location=(10,0,0)
bpy.ops.mesh.primitive_cube_add()
child=bpy.context.object
child.name='Child'
child.location=(3,0,0)
child.parent=parent
child.matrix_parent_inverse=parent.matrix_world.inverted()
bpy.context.view_layer.update()
assert abs(child.matrix_world[0][3]-3)<1e-8
bpy.ops.mesh.primitive_cube_add()
anim=bpy.context.object
anim.location=(1,0,0)
anim.keyframe_insert('location',frame=0)
anim.location=(5,0,0)
anim.keyframe_insert('location',frame=10)
from bpy_extras import anim_utils
ad=anim.animation_data
for fc in anim_utils.action_get_channelbag_for_slot(ad.action, ad.action_slot).fcurves:
    for k in fc.keyframe_points:k.interpolation='LINEAR'
    fc.update()
bpy.context.scene.frame_set(5)
assert abs(anim.location.x-3)<1e-8
"#;
        let (scene, _) = capture(source).unwrap();
        let child = &scene.objects["Child"];
        assert_eq!(child.parent.as_deref(), Some("Parent"));
        assert_eq!(child.transform.translation, [-7., 0., 0.]);
        assert_eq!(scene.animations[0].keyframes[0].value, [1., 0., 0.]);
    }

    #[test]
    fn nonplanar_quad_and_mixed_smoothing() {
        let source = r#"import bpy
bpy.ops.wm.read_factory_settings(use_empty=True)
mesh=bpy.data.meshes.new('M')
mesh.from_pydata([(0,0,0),(1,0,0),(1,1,.1),(0,1,0),(1,0,1)],[],[(0,1,2,3),(1,4,2)])
mesh.polygons[0].use_smooth=False
mesh.polygons[1].use_smooth=True
o=bpy.data.objects.new('mesh',mesh)
bpy.context.collection.objects.link(o)
"#;
        let (scene, _) = capture(source).unwrap();
        let mesh = scene.meshes.values().next().unwrap();
        assert_eq!(mesh.positions.len(), 7); // duplicate two corners across flat/smooth seam
        assert_eq!(mesh.indices.len(), 3);
        assert_eq!(mesh.smooth_angle_deg, 180.);
    }

    #[test]
    fn evaluated_mesh_is_an_independent_modifier_snapshot() {
        let source = r#"import bpy
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_cube_add(size=1)
o=bpy.context.object
mod=o.modifiers.new('Copies','ARRAY')
mod.count=3
mod.relative_offset_displace=(2,0,0)
dg=bpy.context.evaluated_depsgraph_get()
new_mesh=bpy.data.meshes.new_from_object(o.evaluated_get(dg))
o.modifiers.clear()
old=o.data
o.data=new_mesh
assert old.users==0 and new_mesh.users==1
bpy.data.meshes.remove(old)
"#;
        let (scene, _) = capture(source).unwrap();
        let mesh = scene.meshes.values().next().unwrap();
        assert_eq!(mesh.aabb().max.to_array(), [4.5, 0.5, 0.5]);
        assert!((mesh.signed_volume() - 3.).abs() < 1e-9);
    }
    #[test]
    fn invalid_bmesh_attribute_and_duplicate_link_require_fallback() {
        assert!(capture("import bmesh\nbm=bmesh.new()\nbm.nonexistent_property=True").is_err());
        let src = r#"import bpy
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_cube_add()
bpy.context.collection.objects.link(bpy.context.object)
"#;
        assert!(capture(src).is_err());
    }

    #[test]
    fn concave_face_preserves_area() {
        let pts = [[0., 0., 0.], [2., 0., 0.], [2., 2., 0.], [1., 1., 0.], [0., 2., 0.]];
        let f = triangulate_face(&pts, &[0, 1, 2, 3, 4]).unwrap();
        assert_eq!(f.len(), 3);
        assert!((TriMesh::new(pts.to_vec(), f).topology_stats().surface_area - 3.).abs() < 1e-9);
    }

    #[test]
    fn armature_bone_parent_and_ik_reach() {
        let source = r#"import bpy
from mathutils import Matrix
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.fps = 30
scene.frame_start, scene.frame_end = 0, 40
arm_data = bpy.data.armatures.new("RobotArmRig")
arm = bpy.data.objects.new("RobotArm", arm_data)
scene.collection.objects.link(arm)
bpy.context.view_layer.objects.active = arm
bpy.ops.object.mode_set(mode='EDIT')
eb = arm_data.edit_bones
base = eb.new("base"); base.head = (0, 0, 0); base.tail = (0, 0, 0.4)
upper = eb.new("upper"); upper.head = (0, 0, 0.4); upper.tail = (0, 0, 1.2); upper.parent = base; upper.use_connect = True
fore = eb.new("forearm"); fore.head = (0, 0, 1.2); fore.tail = (0, 0.7, 1.2); fore.parent = upper; fore.use_connect = True
bpy.ops.object.mode_set(mode='OBJECT')

def attach(ob, bname):
    world = ob.matrix_world.copy()
    bone = arm_data.bones[bname]
    ob.parent = arm
    ob.parent_type = 'BONE'
    ob.parent_bone = bname
    tail_mat = arm.matrix_world @ bone.matrix_local @ Matrix.Translation((0, bone.length, 0))
    ob.matrix_parent_inverse = tail_mat.inverted()
    ob.matrix_basis = world

bpy.ops.mesh.primitive_cylinder_add(radius=0.15, depth=0.4, vertices=32, location=(0, 0, 0.2))
c = bpy.context.active_object; c.name = "Base"; attach(c, "base")
bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 0.8))
u = bpy.context.active_object; u.name = "Upper"; u.scale = (0.12, 0.12, 0.8); bpy.ops.object.transform_apply(location=False, rotation=False, scale=True); attach(u, "upper")
bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0.35, 1.2))
f = bpy.context.active_object; f.name = "Forearm"; f.scale = (0.1, 0.7, 0.1); bpy.ops.object.transform_apply(location=False, rotation=False, scale=True); attach(f, "forearm")

target = bpy.data.objects.new("IK_Target", None)
scene.collection.objects.link(target)
target.location = (0, 0.7, 1.2); target.keyframe_insert("location", frame=0)
target.location = (0.5, 0.5, 0.6); target.keyframe_insert("location", frame=40)
ik = arm.pose.bones["forearm"].constraints.new('IK')
ik.target = target; ik.chain_count = 2; ik.use_tail = True; ik.use_stretch = False
arm.pose.bones["base"].lock_ik_x = True
arm.pose.bones["base"].lock_ik_y = True
arm.pose.bones["base"].lock_ik_z = True
bpy.ops.export_scene.gltf(filepath="out.glb", export_format='GLB', export_animations=True, export_force_sampling=True, export_frame_range=True)
"#;
        // A baked export samples the IK-evaluated pose (Blender-matching solver) into bone channels.
        let baked_export = source.replace(
            "export_frame_range=True)",
            "export_frame_range=True, export_bake_animation=True)",
        );
        let (_, baked_args) = capture(&baked_export).unwrap();
        assert!(baked_args.iter().any(|a| a == "--glb-bake-ik"));
        let (scene, args) = capture(source).unwrap();
        assert!(!args.iter().any(|a| a == "--glb-bake-ik"));
        assert_eq!(scene.rigs.len(), 1);
        // Three skinned links plus the IK target, an ordinary animated empty as in Blender's glTF.
        assert_eq!(scene.objects.len(), 4);
        assert!(scene.objects["IK_Target"].mesh_id.is_empty());
        let ev0 = evaluate_frame(&scene, 0.0);
        let ev40 = evaluate_frame(&scene, 40.0);
        // Base stays fixed
        assert!((ev0.object_aabb["Base"].min - ev40.object_aabb["Base"].min).length() < 1e-9);
        // Forearm tip reaches target (0.5, 0.5, 0.6) at frame 40
        let (_, _, tip40) = ev40.bone_world[&("RobotArm".into(), "forearm".into())];
        let err = (Vec3::from_array(tip40) - Vec3::new(0.5, 0.5, 0.6)).length();
        assert!(err < 1e-3, "IK tip error too large: {err}");
        // Baking IK produces BoneRotDeg tracks for upper & forearm (+ the target's location)
        let baked = bake_ik_to_bone_tracks(&scene);
        assert_eq!(baked.animations.len(), 3);
        let glb = neoblender_export::export_glb_bytes(&baked).unwrap();
        assert!(glb.len() > 256);
    }

    #[test]
    fn manual_ik_bake_reads_the_evaluated_pose() {
        // Corpus pattern (an05): read the IK-evaluated pose per frame, key it as quaternions, export.
        // The capture's legacy-IK port answers the reads; the asserts are Blender 5.3's frame-40 pose.
        let source = r#"import bpy
from mathutils import Vector
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.frame_start, scene.frame_end = 0, 40
arm_data = bpy.data.armatures.new("Rig")
arm = bpy.data.objects.new("Arm", arm_data)
scene.collection.objects.link(arm)
bpy.context.view_layer.objects.active = arm
bpy.ops.object.mode_set(mode='EDIT')
eb = arm_data.edit_bones
b = eb.new("base"); b.head, b.tail = (0, 0, 0), (0, 0, 0.4)
u = eb.new("upper"); u.head, u.tail = (0, 0, 0.4), (0, 0, 1.2); u.parent = b; u.use_connect = True
f = eb.new("forearm"); f.head, f.tail = (0, 0, 1.2), (0, 0.7, 1.2); f.parent = u; f.use_connect = True
bpy.ops.object.mode_set(mode='OBJECT')
tgt = bpy.data.objects.new("T", None); scene.collection.objects.link(tgt)
tgt.location = (0, 0.7, 1.2); tgt.keyframe_insert("location", frame=0)
tgt.location = (0.5, 0.5, 0.6); tgt.keyframe_insert("location", frame=40)
ik = arm.pose.bones["forearm"].constraints.new('IK'); ik.target = tgt; ik.chain_count = 2
names = ["upper", "forearm"]
keys = {n: [] for n in names}
for fr in range(41):
    scene.frame_set(fr)
    pose = arm.evaluated_get(bpy.context.evaluated_depsgraph_get()).pose
    for n in names:
        pb = arm.pose.bones[n]
        keys[n].append(arm.convert_space(pose_bone=pb, matrix=pose.bones[n].matrix, from_space='POSE', to_space='LOCAL').to_quaternion())
assert (pose.bones["forearm"].matrix @ Vector((0, 0.7, 0)) - Vector((0.5, 0.5, 0.6))).length < 1e-6
assert (pose.bones["upper"].matrix @ Vector((0, 0.8, 0)) - Vector((0.29820162057876587, 0.09742901474237442, 1.1359235048294067))).length < 1e-6
for n in names:
    pb = arm.pose.bones[n]
    for fr, q in enumerate(keys[n]):
        pb.rotation_quaternion = q
        pb.keyframe_insert("rotation_quaternion", frame=fr)
scene.frame_set(0)
bpy.ops.export_scene.gltf(filepath="out.glb", export_format='GLB')
"#;
        // Blender samples the action with IK on top of the keyed pose; it equals IK from rest, which
        // the native bake writes.
        let (scene, args) = capture(source).unwrap();
        assert!(args.iter().any(|a| a == "--glb-bake-ik"));
        let tip = evaluate_frame(&scene, 40.0).bone_world[&("Arm".into(), "forearm".into())].2;
        assert!((Vec3::from_array(tip) - Vec3::new(0.5, 0.5, 0.6)).length() < 1e-6);
        let tail = "scene.frame_set(0)\nbpy.ops.export_scene.gltf(";
        // Keys that are not the IK solution (a rotated base) would export a different pose.
        let base_keys = "base = arm.pose.bones[\"base\"]\nfor fr in range(41):\n    base.rotation_quaternion = (0.7071067811865476, 0, 0, 0.7071067811865476)\n    base.keyframe_insert(\"rotation_quaternion\", frame=fr)\n";
        let err = capture(&source.replace(tail, &format!("{base_keys}{tail}"))).unwrap_err();
        assert!(err.contains("differ from the IK-evaluated pose"), "{err}");
        // A pose read after changing an input without a depsgraph update is not guessed.
        let stale = source.replace(
            tail,
            &format!("tgt.location = (0, 0, 0)\npose.bones[\"upper\"].matrix\n{tail}"),
        );
        assert!(capture(&stale).unwrap_err().contains("without a depsgraph update"));
        // Unsampled exports, .blend saves and static (unkeyed) poses stay on Blender.
        let unsampled = source.replace(
            "export_format='GLB')",
            "export_format='GLB', export_force_sampling=False)",
        );
        assert!(capture(&unsampled).is_err());
        let static_pose = source.replace("pb.keyframe_insert(\"rotation_quaternion\", frame=fr)", "pass");
        assert!(capture(&static_pose)
            .unwrap_err()
            .contains("posed armature bones without keyframes"));
    }

    #[test]
    fn armature_modifier_single_bone_rigid_skin() {
        let source = r#"import bpy
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.frame_start, scene.frame_end = 0, 40
arm_data = bpy.data.armatures.new("Arm")
arm = bpy.data.objects.new("Arm", arm_data)
scene.collection.objects.link(arm)
bpy.context.view_layer.objects.active = arm
bpy.ops.object.mode_set(mode='EDIT')
eb = arm_data.edit_bones
b = eb.new("base"); b.head, b.tail = (0, 0, 0), (0, 0, 0.4)
u = eb.new("upper"); u.head, u.tail = (0, 0, 0.4), (0, 0, 1.2); u.parent = b
f = eb.new("forearm"); f.head, f.tail = (0, 0, 1.2), (0, 0.7, 1.2); f.parent = u
bpy.ops.object.mode_set(mode='OBJECT')
bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0.35, 1.2))
o = bpy.context.object; o.name = "Forearm"; o.scale = (0.1, 0.7, 0.1)
bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
vg = o.vertex_groups.new(name="forearm")
vg.add([v.index for v in o.data.vertices], 1.0, 'REPLACE')
o.parent = arm
m = o.modifiers.new("Armature", 'ARMATURE'); m.object = arm
tgt = bpy.data.objects.new("T", None); scene.collection.objects.link(tgt)
tgt.location = (0, 0.7, 1.2); tgt.keyframe_insert("location", frame=0)
tgt.location = (0.5, 0.5, 0.6); tgt.keyframe_insert("location", frame=40)
ik = arm.pose.bones["forearm"].constraints.new('IK'); ik.target = tgt; ik.chain_count = 2
"#;
        let (scene, _) = capture(source).unwrap();
        assert_eq!(
            scene.objects["Forearm"]
                .rig_attach
                .as_ref()
                .unwrap()
                .bone_name
                .as_deref(),
            Some("forearm")
        );
        let ev0 = evaluate_frame(&scene, 0.0);
        assert!((ev0.object_aabb["Forearm"].max.y - 0.7).abs() < 1e-9);
        let ev40 = evaluate_frame(&scene, 40.0);
        let (_, _, tip40) = ev40.bone_world[&("Arm".into(), "forearm".into())];
        assert!((Vec3::from_array(tip40) - Vec3::new(0.5, 0.5, 0.6)).length() < 1e-3);
    }

    #[test]
    fn armature_multibone_skinning_and_chain_lock_fall_back() {
        // Explicit multiple bone groups retain normalized Blender weights
        let multi = r#"import bpy
bpy.ops.wm.read_factory_settings(use_empty=True)
arm_data = bpy.data.armatures.new("Arm")
arm = bpy.data.objects.new("Arm", arm_data)
bpy.context.scene.collection.objects.link(arm)
bpy.context.view_layer.objects.active = arm
bpy.ops.object.mode_set(mode='EDIT')
b = arm_data.edit_bones.new("b"); b.head=(0,0,0); b.tail=(0,0,1)
c = arm_data.edit_bones.new("c"); c.head=(0,0,1); c.tail=(0,1,1); c.parent=b
bpy.ops.object.mode_set(mode='OBJECT')
bpy.ops.mesh.primitive_cube_add()
o = bpy.context.object
o.vertex_groups.new(name="b").add([0,1,2,3], 1.0, 'REPLACE')
o.vertex_groups.new(name="c").add([4,5,6,7], 1.0, 'REPLACE')
o.parent = arm
m = o.modifiers.new("Armature", 'ARMATURE'); m.object = arm
"#;
        let (scene, _) = capture(multi).unwrap();
        let mesh = scene.meshes.values().next().unwrap();
        assert_eq!(mesh.skin_joints.len(), mesh.positions.len());
        assert_eq!(mesh.skin_joints[0][0], 0);
        assert_eq!(mesh.skin_joints[4][0], 1);
        let mixed = multi.replace(
            "o.parent = arm",
            "o.vertex_groups[0].add([4], .25, 'REPLACE')\no.parent = arm",
        );
        let (scene, _) = capture(&mixed).unwrap();
        let mesh = scene.meshes.values().next().unwrap();
        assert!((mesh.skin_weights[4][0] - 0.2).abs() < 1e-6);
        assert!((mesh.skin_weights[4][1] - 0.8).abs() < 1e-6);

        // Locked IK axis inside the active IK chain must fall back
        let locked_chain = r#"import bpy
bpy.ops.wm.read_factory_settings(use_empty=True)
arm_data = bpy.data.armatures.new("Arm")
arm = bpy.data.objects.new("Arm", arm_data)
bpy.context.scene.collection.objects.link(arm)
bpy.context.view_layer.objects.active = arm
bpy.ops.object.mode_set(mode='EDIT')
b = arm_data.edit_bones.new("b"); b.head=(0,0,0); b.tail=(0,0,1)
c = arm_data.edit_bones.new("c"); c.head=(0,0,1); c.tail=(0,1,1); c.parent=b
bpy.ops.object.mode_set(mode='OBJECT')
tgt = bpy.data.objects.new("T", None); bpy.context.scene.collection.objects.link(tgt)
ik = arm.pose.bones["c"].constraints.new('IK'); ik.target = tgt; ik.chain_count = 2
arm.pose.bones["b"].lock_ik_x = True
"#;
        assert!(capture(locked_chain).is_err());
    }
}
