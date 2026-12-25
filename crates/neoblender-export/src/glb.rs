use neoblender_ir::{
    AnimChannel, AnimTrack, Easing, ImageMap, LightKind, Mat4, Material, Quat, Rig, Scene, Transform, TriMesh, Vec3,
};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::Path;

use crate::object_world_matrix;

mod textures;
pub use textures::packed_texture_issues;
use textures::Packing;

pub(crate) fn needed_objects(scene: &Scene) -> HashSet<String> {
    let mut needed_objects: HashSet<String> = HashSet::new();
    for (id, obj) in &scene.objects {
        if obj.visible {
            let mut cur = Some(id.as_str());
            let mut visited = HashSet::new();
            while let Some(cid) = cur {
                if !visited.insert(cid) {
                    break;
                }
                needed_objects.insert(cid.to_string());
                cur = scene.objects.get(cid).and_then(|o| o.parent.as_deref());
            }
        }
    }

    needed_objects
}

const GLB_MAGIC: u32 = 0x4654_6C67; // "glTF"
const GLB_VERSION: u32 = 2;
const CHUNK_JSON: u32 = 0x4E4F_534A; // "JSON"
const CHUNK_BIN: u32 = 0x004E_4942; // "BIN\0"

const COMP_U16: u32 = 5123;
const COMP_U32: u32 = 5125;
const COMP_F32: u32 = 5126;

const TARGET_ARRAY_BUFFER: u32 = 34962;
const TARGET_ELEMENT_ARRAY_BUFFER: u32 = 34963;

#[inline]
fn sanitize_f32(v: f32) -> f32 {
    if v.is_finite() {
        v
    } else {
        0.0
    }
}

#[inline]
fn sanitize_f64(v: f64) -> f64 {
    if v.is_finite() {
        v
    } else {
        0.0
    }
}

// Camera/light local -Z points forward in glTF. Build the basis directly
// in glTF world coordinates, rather than conjugating a Z-up object's axes.
pub(crate) fn view_pose(position: [f64; 3], target: [f64; 3], up: [f64; 3]) -> [f64; 4] {
    let p = Vec3::from_array(z_to_y(position));
    let t = Vec3::from_array(z_to_y(target));
    let z = (p - t).normalized();
    let mut x = Vec3::from_array(z_to_y(up)).cross(z).normalized();
    if x.dot(x) < 1e-8 {
        x = Vec3::new(1.0, 0.0, 0.0).cross(z).normalized();
    }
    let y = z.cross(x).normalized();
    let q = Quat::from_basis(x, y, z);
    [q.x, q.y, q.z, q.w]
}

/// NeoBlender Z-up -> glTF Y-up: (x, y, z) -> (x, z, -y) (det = +1).
#[inline]
pub(crate) fn z_to_y(p: [f64; 3]) -> [f64; 3] {
    [p[0], p[2], -p[1]]
}

/// glTF Y-up -> NeoBlender Z-up: (x, y, z) -> (x, -z, y) (det = +1).
#[inline]
pub(crate) fn y_to_z(p: [f64; 3]) -> [f64; 3] {
    [p[0], -p[2], p[1]]
}

/// Conjugates a Z-up quaternion into Y-up: C * R(q) * C^-1.
#[inline]
pub(crate) fn quat_z_to_y(q: Quat) -> [f64; 4] {
    let qn = q.normalized();
    [qn.x, qn.z, -qn.y, qn.w]
}

/// Conjugates a Z-up scale vector into Y-up: C * S * C^-1.
#[inline]
pub(crate) fn scale_z_to_y(s: [f64; 3]) -> [f64; 3] {
    [s[0], s[2], s[1]]
}

/// An object's pose at the timeline start: its rest transform with its own translation / rotation / scale tracks
/// sampled there (track values replace the rest values, as in `evaluate_frame`). Used as the static node TRS,
/// so viewers that do not play the animation show the same frame-start pose as hb's previews, `.blend` export
/// and Blender's glTF exporter, not the pre-animation rest transform.
fn start_pose(scene: &Scene, obj_id: &str, rest: &Transform) -> Transform {
    let f = scene.timeline.start_frame as f64;
    let mut t = *rest;
    for track in scene.animations.iter().filter(|tr| tr.target_id == obj_id) {
        let Some(v) = track.sample(f) else { continue };
        match track.channel {
            AnimChannel::Translation => t.translation = v,
            AnimChannel::RotationDeg => t.rotation_deg = v,
            AnimChannel::Scale => t.scale = v,
            _ => {}
        }
    }
    t
}

/// Converts a NeoBlender Transform (Z-up, scene units) into glTF TRS (Y-up, meters).
fn trs_to_gltf(t: &Transform, unit_scale: f64) -> ([f64; 3], [f64; 4], [f64; 3]) {
    let tg = z_to_y(t.translation);
    let trans = [tg[0] * unit_scale, tg[1] * unit_scale, tg[2] * unit_scale];
    let rot = quat_z_to_y(Quat::from_euler_xyz_deg(t.rotation_deg));
    let scale = scale_z_to_y(t.scale);
    (trans, rot, scale)
}

/// Converts a NeoBlender 4x4 matrix (Z-up, scene units) into glTF 4x4 matrix (Y-up, meters).
/// Computes S_u * C * M * C^-1 * S_u^-1.
fn mat4_hb_to_gltf(m: &Mat4, unit_scale: f64) -> Mat4 {
    let c = Mat4 {
        cols: [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
    };
    let c_inv = Mat4 {
        cols: [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
    };
    let mut g = c.mul(m).mul(&c_inv);
    g.cols[3][0] *= unit_scale;
    g.cols[3][1] *= unit_scale;
    g.cols[3][2] *= unit_scale;
    g
}

fn trs_to_mat4(t: [f64; 3], q: [f64; 4], s: [f64; 3]) -> Mat4 {
    let quat = Quat {
        x: q[0],
        y: q[1],
        z: q[2],
        w: q[3],
    }
    .normalized();
    Mat4::from_trs(Vec3::from_array(t), quat, Vec3::from_array(s))
}

fn mat3_to_quat(c0: Vec3, c1: Vec3, c2: Vec3) -> Quat {
    let r00 = c0.x;
    let r10 = c0.y;
    let r20 = c0.z;
    let r01 = c1.x;
    let r11 = c1.y;
    let r21 = c1.z;
    let r02 = c2.x;
    let r12 = c2.y;
    let r22 = c2.z;

    let trace = r00 + r11 + r22;
    let (x, y, z, w) = if trace > 0.0 {
        let s = 2.0 * (trace + 1.0).max(1e-16).sqrt();
        ((r21 - r12) / s, (r02 - r20) / s, (r10 - r01) / s, 0.25 * s)
    } else if r00 > r11 && r00 > r22 {
        let s = 2.0 * (1.0 + r00 - r11 - r22).max(1e-16).sqrt();
        (0.25 * s, (r01 + r10) / s, (r02 + r20) / s, (r21 - r12) / s)
    } else if r11 > r22 {
        let s = 2.0 * (1.0 + r11 - r00 - r22).max(1e-16).sqrt();
        ((r01 + r10) / s, 0.25 * s, (r12 + r21) / s, (r02 - r20) / s)
    } else {
        let s = 2.0 * (1.0 + r22 - r00 - r11).max(1e-16).sqrt();
        ((r02 + r20) / s, (r12 + r21) / s, 0.25 * s, (r10 - r01) / s)
    };
    Quat { x, y, z, w }.normalized()
}

fn decompose_mat4(m: &Mat4) -> ([f64; 3], [f64; 4], [f64; 3]) {
    let t = [m.cols[3][0], m.cols[3][1], m.cols[3][2]];
    let mut c0 = Vec3::new(m.cols[0][0], m.cols[0][1], m.cols[0][2]);
    let c1 = Vec3::new(m.cols[1][0], m.cols[1][1], m.cols[1][2]);
    let c2 = Vec3::new(m.cols[2][0], m.cols[2][1], m.cols[2][2]);

    let mut sx = c0.length();
    let sy = c1.length();
    let sz = c2.length();

    let det = c0.dot(c1.cross(c2));
    if det < 0.0 {
        sx = -sx;
        c0 = -c0;
    }

    let r0 = if sx.abs() > 1e-12 { c0 / sx.abs() } else { Vec3::X };
    let r1 = if sy > 1e-12 { c1 / sy } else { Vec3::Y };
    let r2 = if sz > 1e-12 { c2 / sz } else { Vec3::Z };

    let q = mat3_to_quat(r0, r1, r2);
    (t, [q.x, q.y, q.z, q.w], [sx, sy, sz])
}

fn is_approx_zero_vec3(v: [f64; 3]) -> bool {
    v[0].abs() < 1e-9 && v[1].abs() < 1e-9 && v[2].abs() < 1e-9
}

fn is_approx_one_vec3(v: [f64; 3]) -> bool {
    (v[0] - 1.0).abs() < 1e-9 && (v[1] - 1.0).abs() < 1e-9 && (v[2] - 1.0).abs() < 1e-9
}

fn is_approx_identity_quat(q: [f64; 4]) -> bool {
    q[0].abs() < 1e-9 && q[1].abs() < 1e-9 && q[2].abs() < 1e-9 && (q[3].abs() - 1.0).abs() < 1e-9
}

fn write_trs_to_node(node: &mut Map<String, Value>, t: [f64; 3], r: [f64; 4], s: [f64; 3]) {
    if !is_approx_zero_vec3(t) {
        node.insert(
            "translation".to_string(),
            json!([sanitize_f64(t[0]), sanitize_f64(t[1]), sanitize_f64(t[2])]),
        );
    }
    if !is_approx_identity_quat(r) {
        node.insert(
            "rotation".to_string(),
            json!([
                sanitize_f64(r[0]),
                sanitize_f64(r[1]),
                sanitize_f64(r[2]),
                sanitize_f64(r[3])
            ]),
        );
    }
    if !is_approx_one_vec3(s) {
        node.insert(
            "scale".to_string(),
            json!([sanitize_f64(s[0]), sanitize_f64(s[1]), sanitize_f64(s[2])]),
        );
    }
}

struct BinBuilder {
    data: Vec<u8>,
    buffer_views: Vec<Value>,
    accessors: Vec<Value>,
}

impl BinBuilder {
    fn new() -> Self {
        Self {
            data: Vec::new(),
            buffer_views: Vec::new(),
            accessors: Vec::new(),
        }
    }

    fn align4(&mut self) {
        while self.data.len() % 4 != 0 {
            self.data.push(0);
        }
    }

    fn push_view(&mut self, bytes: &[u8], target: Option<u32>) -> usize {
        self.align4();
        let offset = self.data.len();
        self.data.extend_from_slice(bytes);
        let bv_idx = self.buffer_views.len();
        let mut bv = Map::new();
        bv.insert("buffer".to_string(), json!(0));
        bv.insert("byteOffset".to_string(), json!(offset));
        bv.insert("byteLength".to_string(), json!(bytes.len()));
        if let Some(t) = target {
            bv.insert("target".to_string(), json!(t));
        }
        self.buffer_views.push(Value::Object(bv));
        bv_idx
    }

    fn push_f32_vec3(&mut self, vals: &[[f32; 3]], target: Option<u32>, with_minmax: bool) -> usize {
        let mut bytes = Vec::with_capacity(vals.len() * 12);
        let mut min_v = [f32::INFINITY; 3];
        let mut max_v = [f32::NEG_INFINITY; 3];
        for v in vals {
            let x = sanitize_f32(v[0]);
            let y = sanitize_f32(v[1]);
            let z = sanitize_f32(v[2]);
            min_v[0] = min_v[0].min(x);
            min_v[1] = min_v[1].min(y);
            min_v[2] = min_v[2].min(z);
            max_v[0] = max_v[0].max(x);
            max_v[1] = max_v[1].max(y);
            max_v[2] = max_v[2].max(z);
            bytes.extend_from_slice(&x.to_le_bytes());
            bytes.extend_from_slice(&y.to_le_bytes());
            bytes.extend_from_slice(&z.to_le_bytes());
        }
        let bv = self.push_view(&bytes, target);
        let acc_idx = self.accessors.len();
        let mut acc = Map::new();
        acc.insert("bufferView".to_string(), json!(bv));
        acc.insert("componentType".to_string(), json!(COMP_F32));
        acc.insert("count".to_string(), json!(vals.len()));
        acc.insert("type".to_string(), json!("VEC3"));
        if with_minmax && !vals.is_empty() {
            acc.insert("min".to_string(), json!([min_v[0], min_v[1], min_v[2]]));
            acc.insert("max".to_string(), json!([max_v[0], max_v[1], max_v[2]]));
        }
        self.accessors.push(Value::Object(acc));
        acc_idx
    }

    fn push_f32_vec2(&mut self, vals: &[[f32; 2]], target: Option<u32>) -> usize {
        let mut bytes = Vec::with_capacity(vals.len() * 8);
        for v in vals {
            bytes.extend_from_slice(&sanitize_f32(v[0]).to_le_bytes());
            bytes.extend_from_slice(&sanitize_f32(v[1]).to_le_bytes());
        }
        let bv = self.push_view(&bytes, target);
        let acc_idx = self.accessors.len();
        self.accessors.push(json!({
            "bufferView": bv,
            "componentType": COMP_F32,
            "count": vals.len(),
            "type": "VEC2"
        }));
        acc_idx
    }

    fn push_f32_vec4(&mut self, vals: &[[f32; 4]], target: Option<u32>) -> usize {
        let mut bytes = Vec::with_capacity(vals.len() * 16);
        for v in vals {
            for &c in v {
                bytes.extend_from_slice(&sanitize_f32(c).to_le_bytes());
            }
        }
        let bv = self.push_view(&bytes, target);
        let acc_idx = self.accessors.len();
        self.accessors.push(json!({
            "bufferView": bv,
            "componentType": COMP_F32,
            "count": vals.len(),
            "type": "VEC4"
        }));
        acc_idx
    }

    fn push_u16_vec4(&mut self, vals: &[[u16; 4]], target: Option<u32>) -> usize {
        let mut bytes = Vec::with_capacity(vals.len() * 8);
        for v in vals {
            for &c in v {
                bytes.extend_from_slice(&c.to_le_bytes());
            }
        }
        let bv = self.push_view(&bytes, target);
        let acc_idx = self.accessors.len();
        self.accessors.push(json!({
            "bufferView": bv,
            "componentType": COMP_U16,
            "count": vals.len(),
            "type": "VEC4"
        }));
        acc_idx
    }

    fn push_f32_scalar(&mut self, vals: &[f32], with_minmax: bool) -> usize {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        let mut min_v = f32::INFINITY;
        let mut max_v = f32::NEG_INFINITY;
        for &v in vals {
            let s = sanitize_f32(v);
            min_v = min_v.min(s);
            max_v = max_v.max(s);
            bytes.extend_from_slice(&s.to_le_bytes());
        }
        let bv = self.push_view(&bytes, None);
        let acc_idx = self.accessors.len();
        let mut acc = Map::new();
        acc.insert("bufferView".to_string(), json!(bv));
        acc.insert("componentType".to_string(), json!(COMP_F32));
        acc.insert("count".to_string(), json!(vals.len()));
        acc.insert("type".to_string(), json!("SCALAR"));
        if with_minmax && !vals.is_empty() {
            acc.insert("min".to_string(), json!([min_v]));
            acc.insert("max".to_string(), json!([max_v]));
        }
        self.accessors.push(Value::Object(acc));
        acc_idx
    }

    fn push_f32_mat4(&mut self, mats: &[Mat4]) -> usize {
        let mut bytes = Vec::with_capacity(mats.len() * 64);
        for m in mats {
            for c in 0..4 {
                for r in 0..4 {
                    bytes.extend_from_slice(&sanitize_f32(m.cols[c][r] as f32).to_le_bytes());
                }
            }
        }
        let bv = self.push_view(&bytes, None);
        let acc_idx = self.accessors.len();
        self.accessors.push(json!({
            "bufferView": bv,
            "componentType": COMP_F32,
            "count": mats.len(),
            "type": "MAT4"
        }));
        acc_idx
    }

    fn push_indices(&mut self, indices: &[[u32; 3]], vert_count: usize) -> usize {
        let count = indices.len() * 3;
        // glTF 2.0 reserves 0xFFFF for primitive restart, so use u16 only when max index < 65535.
        if vert_count < 65535 {
            let mut bytes = Vec::with_capacity(count * 2);
            for tri in indices {
                for &idx in tri {
                    bytes.extend_from_slice(&(idx as u16).to_le_bytes());
                }
            }
            let bv = self.push_view(&bytes, Some(TARGET_ELEMENT_ARRAY_BUFFER));
            let acc_idx = self.accessors.len();
            self.accessors.push(json!({
                "bufferView": bv,
                "componentType": COMP_U16,
                "count": count,
                "type": "SCALAR"
            }));
            acc_idx
        } else {
            let mut bytes = Vec::with_capacity(count * 4);
            for tri in indices {
                for &idx in tri {
                    bytes.extend_from_slice(&idx.to_le_bytes());
                }
            }
            let bv = self.push_view(&bytes, Some(TARGET_ELEMENT_ARRAY_BUFFER));
            let acc_idx = self.accessors.len();
            self.accessors.push(json!({
                "bufferView": bv,
                "componentType": COMP_U32,
                "count": count,
                "type": "SCALAR"
            }));
            acc_idx
        }
    }
}

#[derive(Clone, Copy)]
struct BaseGeomAccessors {
    position: usize,
    normal: usize,
    texcoord: Option<usize>,
    texcoord1: Option<usize>,
    indices: usize,
}

/// Images / samplers / textures written for material image maps, deduplicated (file, sampler).
#[derive(Default)]
struct TextureWriter {
    sources: neoblender_ir::SceneImages,
    error: Option<String>,
    images: Vec<Value>,
    samplers: Vec<Value>,
    textures: Vec<Value>,
    image_of: HashMap<String, Option<usize>>,
    packed_of: HashMap<textures::Key, Option<usize>>,
    sampler_of: HashMap<(u32, u32, bool), usize>,
    texture_of: HashMap<(usize, usize), usize>,
}

impl TextureWriter {
    /// glTF `textureInfo` for an image map (embedding the PNG / JPEG file into the BIN chunk once), or `None`
    /// when the file cannot be read or is not PNG / JPEG (reported on stderr).
    fn info(
        &mut self,
        bin: &mut BinBuilder,
        map: &ImageMap,
        extensions_used: &mut BTreeSet<String>,
    ) -> Option<Map<String, Value>> {
        let image = match self.image_of.get(&map.path) {
            Some(i) => (*i)?,
            None => {
                let res = if let Some(image) = self.sources.get(&map.path) {
                    use neoblender_image::ImageExt;
                    image.encode_png().map(|b| (b, "png"))
                } else {
                    std::fs::read(&map.path)
                        .map_err(|e| e.to_string())
                        .and_then(|b| crate::gltf_import::image_kind(&b).map(|k| (b, k)))
                };
                let idx = match res {
                    Ok((bytes, kind)) => {
                        let bv = bin.push_view(&bytes, None);
                        let mime = if kind == "png" { "image/png" } else { "image/jpeg" };
                        let name = Path::new(&map.path)
                            .file_stem()
                            .and_then(|s| s.to_str())
                            .unwrap_or("image")
                            .to_string();
                        self.images
                            .push(json!({ "name": name, "bufferView": bv, "mimeType": mime }));
                        Some(self.images.len() - 1)
                    }
                    Err(e) => {
                        if self.sources.get(&map.path).is_some()
                            || cfg!(all(target_arch = "wasm32", target_os = "unknown"))
                        {
                            self.error
                                .get_or_insert_with(|| format!("texture '{}' not embedded: {e}", map.path));
                        } else {
                            eprintln!("neoblender glb export: texture '{}' not embedded: {e}", map.path);
                        }
                        None
                    }
                };
                self.image_of.insert(map.path.clone(), idx);
                idx?
            }
        };
        Some(self.info_for_image(map, image, extensions_used))
    }

    fn info_for_image(
        &mut self,
        map: &ImageMap,
        image: usize,
        extensions_used: &mut BTreeSet<String>,
    ) -> Map<String, Value> {
        let gl_wrap = |w: u32| match w {
            1001 => 33071,
            1002 => 33648,
            _ => 10497,
        };
        let skey = (map.wrap_s, map.wrap_t, map.nearest);
        let sampler = *self.sampler_of.entry(skey).or_insert_with(|| {
            let (mag, min) = if map.nearest { (9728, 9728) } else { (9729, 9987) };
            self.samplers.push(json!({
                "magFilter": mag, "minFilter": min, "wrapS": gl_wrap(map.wrap_s), "wrapT": gl_wrap(map.wrap_t)
            }));
            self.samplers.len() - 1
        });
        let texture = *self.texture_of.entry((image, sampler)).or_insert_with(|| {
            self.textures.push(json!({ "source": image, "sampler": sampler }));
            self.textures.len() - 1
        });
        let mut info = Map::new();
        info.insert("index".into(), json!(texture));
        if map.uv_set == 1 {
            info.insert("texCoord".into(), json!(1));
        }
        // glTF samples v downwards from the image's first row (NeoBlender's flip_y = false). A flip_y map
        // (three.js convention) samples 1 - v: fold that flip into the UV transform.
        let t = map.transform;
        let (a, b, c, d, e, f) = if map.flip_y {
            (t[0], -t[1], t[3], -t[4], t[6], 1.0 - t[7])
        } else {
            (t[0], t[1], t[3], t[4], t[6], t[7])
        };
        let identity = (a - 1.0).abs() < 1e-7
            && b.abs() < 1e-7
            && c.abs() < 1e-7
            && (d - 1.0).abs() < 1e-7
            && e.abs() < 1e-7
            && f.abs() < 1e-7;
        if !identity {
            // KHR_texture_transform = T(offset) R(rotation) S(scale): columns (cos sx, -sin sx), (sin sy, cos sy).
            let rot = (-b as f64).atan2(a as f64);
            let (sin, cos) = rot.sin_cos();
            let sx = (a as f64 * cos - b as f64 * sin) as f32;
            let sy = (c as f64 * sin + d as f64 * cos) as f32;
            if (a * c + b * d).abs() > 1e-4 * (a.abs() + b.abs() + c.abs() + d.abs()).max(1e-6) {
                eprintln!(
                    "neoblender glb export: texture '{}' has a sheared UV transform; KHR_texture_transform approximates it",
                    map.path
                );
            }
            let mut tt = Map::new();
            tt.insert("offset".into(), json!([sanitize_f32(e), sanitize_f32(f)]));
            if rot.abs() > 1e-9 {
                tt.insert("rotation".into(), json!(sanitize_f64(rot)));
            }
            tt.insert("scale".into(), json!([sanitize_f32(sx), sanitize_f32(sy)]));
            if map.uv_set == 1 {
                tt.insert("texCoord".into(), json!(1));
            }
            info.insert(
                "extensions".into(),
                json!({ "KHR_texture_transform": Value::Object(tt) }),
            );
            extensions_used.insert("KHR_texture_transform".to_string());
        }
        info
    }
}

fn build_material_json(
    mat: &Material,
    unit_scale: f64,
    extensions_used: &mut BTreeSet<String>,
    tex: &mut TextureWriter,
    bin: &mut BinBuilder,
) -> Value {
    let mut m = Map::new();
    m.insert("name".to_string(), json!(mat.name));

    // Blender's glTF exporter cannot bake a procedural roughness graph and leaves the factor
    // at the glTF default (1.0); keep that export semantics for captured node graphs.
    let graph_roughness = mat
        .graph
        .as_ref()
        .is_some_and(|g| g.roughness_map.is_some() || g.roughness_direct);
    let base_color = [
        sanitize_f32(mat.base_color[0].clamp(0.0, 1.0)),
        sanitize_f32(mat.base_color[1].clamp(0.0, 1.0)),
        sanitize_f32(mat.base_color[2].clamp(0.0, 1.0)),
        sanitize_f32(mat.alpha.clamp(0.0, 1.0)),
    ];
    m.insert(
        "pbrMetallicRoughness".to_string(),
        json!({
            "baseColorFactor": base_color,
            "metallicFactor": sanitize_f32(mat.metallic.clamp(0.0, 1.0)),
            "roughnessFactor": if graph_roughness { 1.0 } else { sanitize_f32(mat.roughness.clamp(0.0, 1.0)) },
        }),
    );

    let maps = mat.maps.as_ref();
    if maps.is_some_and(|mp| mp.alpha_test > 0.0) {
        m.insert("alphaMode".to_string(), json!("MASK"));
        m.insert(
            "alphaCutoff".to_string(),
            json!(sanitize_f32(maps.map_or(0.5, |mp| mp.alpha_test))),
        );
    } else if maps.is_some_and(|mp| mp.transparent)
        || (mat.thickness.is_some() && mat.alpha < 1.0)
        || (mat.thickness.is_none() && (mat.alpha < 0.99 || mat.transmission > 0.0))
    {
        // Imported KHR transmission is independent of alpha blending.
        // Retain the legacy preview behavior for native glass presets.
        m.insert("alphaMode".to_string(), json!("BLEND"));
    }

    let mut exts = Map::new();

    // Image maps: embedded PNG / JPEG textures.
    if let Some(mp) = maps {
        let pbr = m
            .get_mut("pbrMetallicRoughness")
            .and_then(Value::as_object_mut)
            .unwrap();
        if mp.unlit {
            // KHR_materials_unlit: color = baseColorFactor * baseColorTexture (NeoBlender: emission * map).
            pbr.insert(
                "baseColorFactor".into(),
                json!([
                    sanitize_f32(mat.emission[0].clamp(0.0, 1.0)),
                    sanitize_f32(mat.emission[1].clamp(0.0, 1.0)),
                    sanitize_f32(mat.emission[2].clamp(0.0, 1.0)),
                    sanitize_f32(mat.alpha.clamp(0.0, 1.0)),
                ]),
            );
            exts.insert("KHR_materials_unlit".into(), json!({}));
            extensions_used.insert("KHR_materials_unlit".into());
        }
        if let Some(info) = tex.combined(
            bin,
            Packing::BaseAlpha,
            mp.base_color.as_ref(),
            mp.alpha.as_ref(),
            extensions_used,
        ) {
            pbr.insert("baseColorTexture".into(), Value::Object(info));
        }
        if let Some(info) = tex.combined(
            bin,
            Packing::RoughMetal,
            mp.roughness.as_ref(),
            mp.metallic.as_ref(),
            extensions_used,
        ) {
            pbr.insert("metallicRoughnessTexture".into(), Value::Object(info));
        }
        if let Some(t) = &mp.normal {
            if let Some(mut info) = tex.info(bin, t, extensions_used) {
                // NeoBlender perturbs along +dP/dv of the (unflipped) map UV; glTF's green axis points up the
                // image (-dP/dv of its v-down coordinate). See gltf_import for the inverse mapping.
                let s = if t.flip_y {
                    mp.normal_scale[1]
                } else {
                    -mp.normal_scale[1]
                };
                if (mp.normal_scale[0] - s).abs() > 1e-4 {
                    eprintln!(
                        "neoblender glb export: material '{}' normal scale {:?} has no exact glTF equivalent",
                        mat.name, mp.normal_scale
                    );
                }
                if (s - 1.0).abs() > 1e-6 {
                    info.insert("scale".into(), json!(sanitize_f32(s)));
                }
                m.insert("normalTexture".into(), Value::Object(info));
            }
        }
        if let Some(t) = &mp.ao {
            if let Some(mut info) = tex.info(bin, t, extensions_used) {
                if (mp.ao_strength - 1.0).abs() > 1e-6 {
                    info.insert("strength".into(), json!(sanitize_f32(mp.ao_strength.clamp(0.0, 1.0))));
                }
                m.insert("occlusionTexture".into(), Value::Object(info));
            }
        }
        if !mp.unlit {
            if let Some(info) = mp.emissive.as_ref().and_then(|t| tex.info(bin, t, extensions_used)) {
                m.insert("emissiveTexture".into(), Value::Object(info));
            }
        }
    }

    // Emissive + KHR_materials_emissive_strength
    let em_max = mat.emission[0].max(mat.emission[1]).max(mat.emission[2]);
    if mat.emission_strength > 0.0 && em_max > 0.0 && !maps.is_some_and(|mp| mp.unlit) {
        let raw = [
            mat.emission[0] * mat.emission_strength,
            mat.emission[1] * mat.emission_strength,
            mat.emission[2] * mat.emission_strength,
        ];
        let raw_max = raw[0].max(raw[1]).max(raw[2]);
        if em_max <= 1.0 && mat.emission_strength > 1.0 {
            m.insert(
                "emissiveFactor".to_string(),
                json!([
                    sanitize_f32(mat.emission[0].clamp(0.0, 1.0)),
                    sanitize_f32(mat.emission[1].clamp(0.0, 1.0)),
                    sanitize_f32(mat.emission[2].clamp(0.0, 1.0)),
                ]),
            );
            exts.insert(
                "KHR_materials_emissive_strength".to_string(),
                json!({ "emissiveStrength": sanitize_f32(mat.emission_strength) }),
            );
            extensions_used.insert("KHR_materials_emissive_strength".to_string());
        } else if raw_max > 1.0 {
            m.insert(
                "emissiveFactor".to_string(),
                json!([
                    sanitize_f32((raw[0] / raw_max).clamp(0.0, 1.0)),
                    sanitize_f32((raw[1] / raw_max).clamp(0.0, 1.0)),
                    sanitize_f32((raw[2] / raw_max).clamp(0.0, 1.0)),
                ]),
            );
            exts.insert(
                "KHR_materials_emissive_strength".to_string(),
                json!({ "emissiveStrength": sanitize_f32(raw_max) }),
            );
            extensions_used.insert("KHR_materials_emissive_strength".to_string());
        } else {
            m.insert(
                "emissiveFactor".to_string(),
                json!([
                    sanitize_f32(raw[0].clamp(0.0, 1.0)),
                    sanitize_f32(raw[1].clamp(0.0, 1.0)),
                    sanitize_f32(raw[2].clamp(0.0, 1.0)),
                ]),
            );
        }
    }

    // KHR_materials_ior
    if mat.ior > 0.0 && ((mat.ior - 1.5).abs() > 1e-3 || mat.transmission > 0.0) {
        exts.insert("KHR_materials_ior".to_string(), json!({ "ior": sanitize_f32(mat.ior) }));
        extensions_used.insert("KHR_materials_ior".to_string());
    }

    // KHR_materials_anisotropy (Blender's glTF writes the Principled strength, rotation 0 omitted)
    if mat.anisotropic > 0.0 {
        exts.insert(
            "KHR_materials_anisotropy".to_string(),
            json!({ "anisotropyStrength": sanitize_f32(mat.anisotropic.clamp(0.0, 1.0)) }),
        );
        extensions_used.insert("KHR_materials_anisotropy".to_string());
    }

    // KHR_materials_transmission
    if mat.transmission > 0.0 {
        exts.insert(
            "KHR_materials_transmission".to_string(),
            json!({ "transmissionFactor": sanitize_f32(mat.transmission.clamp(0.0, 1.0)) }),
        );
        extensions_used.insert("KHR_materials_transmission".to_string());
        // Preserve the optical depth when geometry is converted to meters.
        // An absent volume already denotes a thin sheet in glTF. Keep
        // authored attenuation controls even when the slab is thin or
        // the attenuation distance is still infinite.
        let distance = mat.attenuation_distance.filter(|d| *d > 0.0 && d.is_finite());
        if let Some(t) = mat.thickness.filter(|t| {
            t.is_finite() && *t >= 0.0 && (*t > 0.0 || distance.is_some() || mat.attenuation_color.is_some())
        }) {
            let mut volume = json!({ "thicknessFactor": f64::from(t) * unit_scale });
            if let Some(d) = distance {
                volume["attenuationDistance"] = json!(f64::from(d) * unit_scale);
            }
            if let Some(rgb) = mat.attenuation_color {
                volume["attenuationColor"] = json!(rgb.map(|c| sanitize_f32(c.clamp(0.0, 1.0))));
            }
            exts.insert("KHR_materials_volume".into(), volume);
            extensions_used.insert("KHR_materials_volume".into());
        }
    }

    // KHR_materials_clearcoat
    if mat.clearcoat > 0.0 {
        exts.insert(
            "KHR_materials_clearcoat".to_string(),
            json!({
                "clearcoatFactor": sanitize_f32(mat.clearcoat.clamp(0.0, 1.0)),
                "clearcoatRoughnessFactor": sanitize_f32(mat.clearcoat_roughness.clamp(0.0, 1.0)),
            }),
        );
        extensions_used.insert("KHR_materials_clearcoat".to_string());
    }

    if !exts.is_empty() {
        m.insert("extensions".to_string(), Value::Object(exts));
    }

    Value::Object(m)
}

fn point_segment_dist_sq(p: Vec3, a: Vec3, b: Vec3) -> f64 {
    let ab = b - a;
    let len_sq = ab.length_sq();
    if len_sq < 1e-12 {
        return (p - a).length_sq();
    }
    let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    let proj = a + ab * t;
    (p - proj).length_sq()
}

fn compute_smooth_skin_weights(mesh: &TriMesh, obj_world_hb: &Mat4, rig: &Rig) -> (Vec<[u16; 4]>, Vec<[f32; 4]>) {
    let n_verts = mesh.positions.len();
    let n_bones = rig.bones.len();

    if mesh.skin_joints.len() == n_verts && mesh.skin_weights.len() == n_verts && n_bones > 0 {
        let mut joints = Vec::with_capacity(n_verts);
        let mut weights = Vec::with_capacity(n_verts);
        let max_j = (n_bones - 1) as u16;
        for i in 0..n_verts {
            let j = mesh.skin_joints[i];
            let w = mesh.skin_weights[i];
            let jc = [j[0].min(max_j), j[1].min(max_j), j[2].min(max_j), j[3].min(max_j)];
            let sum = w[0].max(0.0) + w[1].max(0.0) + w[2].max(0.0) + w[3].max(0.0);
            let wc = if sum > 1e-6 {
                [
                    w[0].max(0.0) / sum,
                    w[1].max(0.0) / sum,
                    w[2].max(0.0) / sum,
                    w[3].max(0.0) / sum,
                ]
            } else {
                [1.0, 0.0, 0.0, 0.0]
            };
            joints.push(jc);
            weights.push(wc);
        }
        return (joints, weights);
    }

    let rig_inv = rig.origin.to_mat4().inverse().unwrap_or(Mat4::IDENTITY);
    let to_rig = rig_inv.mul(obj_world_hb);

    let mut joints = Vec::with_capacity(n_verts);
    let mut weights = Vec::with_capacity(n_verts);

    for &pos in &mesh.positions {
        let p_rig = to_rig.transform_point(Vec3::from_array(pos));
        let mut dists: Vec<(usize, f64)> = rig
            .bones
            .iter()
            .enumerate()
            .map(|(bi, b)| {
                let d2 = point_segment_dist_sq(p_rig, Vec3::from_array(b.head), Vec3::from_array(b.tail));
                (bi, d2)
            })
            .collect();
        dists.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

        let mut j = [0u16; 4];
        let mut w = [0.0f32; 4];
        let k = dists.len().min(4);
        let mut sum = 0.0f64;
        let mut raw_w = [0.0f64; 4];
        for slot in 0..k {
            j[slot] = dists[slot].0 as u16;
            let inv_w = 1.0 / (dists[slot].1 + 1e-4).powi(2);
            raw_w[slot] = inv_w;
            sum += inv_w;
        }
        if sum > 1e-12 {
            for slot in 0..k {
                w[slot] = (raw_w[slot] / sum) as f32;
            }
        } else {
            w[0] = 1.0;
        }
        joints.push(j);
        weights.push(w);
    }

    (joints, weights)
}

fn mat4_quantized_key(m: &Mat4) -> [i64; 16] {
    let mut k = [0i64; 16];
    for c in 0..4 {
        for r in 0..4 {
            k[c * 4 + r] = (m.cols[c][r] * 1e6).round() as i64;
        }
    }
    k
}

struct RigExportInfo {
    root_node: usize,
    joint_nodes: Vec<usize>,
    bone_world_gltf: Vec<Mat4>,
    bone_index_by_name: HashMap<String, usize>,
}

/// Export a NeoBlender `Scene` into a valid glTF 2.0 binary (`.glb`) byte buffer.
pub fn export_glb_bytes(scene: &Scene) -> Result<Vec<u8>, String> {
    export_glb_bytes_with_camera_specs(scene, &BTreeMap::new())
}

// Optional source-specific camera projection metadata: [aspect, znear, zfar].
// Keep the public default camera export behavior unchanged.
fn export_glb_bytes_with_camera_specs(
    scene: &Scene,
    camera_specs: &BTreeMap<String, [f64; 3]>,
) -> Result<Vec<u8>, String> {
    // glTF stores one normal per vertex. Only visible geometry without
    // authored normals needs split corners. Share the exact same split
    // mesh between geometry and skin accessors, including instances.
    let mut split = HashMap::new();
    for obj in scene.objects.values().filter(|obj| obj.visible) {
        if let Some(mesh) = scene.meshes.get(&obj.mesh_id) {
            if !mesh.source_normals || mesh.normals.len() != mesh.positions.len() {
                split
                    .entry(obj.mesh_id.as_str())
                    .or_insert_with(|| mesh.with_split_corner_normals().0);
            }
        }
    }
    let mesh_for = |id: &str| split.get(id).or_else(|| scene.meshes.get(id));
    let unit_scale = scene.units.to_meters_scale();
    let mut bin = BinBuilder::new();
    let mut extensions_used = BTreeSet::<String>::new();
    let mut textures = TextureWriter {
        sources: scene.images.clone(),
        ..TextureWriter::default()
    };

    // 1. Only pack materials referenced by the emitted primitives. An
    // editing session retains old materials across replacements, helper
    // imports and deletes. Their images do not belong in the exported file.
    let used_materials = scene.surface_material_ids();
    let mut materials_json: Vec<Value> = Vec::new();
    let mut mat_id_to_idx: HashMap<String, usize> = HashMap::new();
    for (mat_id, mat) in &scene.materials {
        if !used_materials.contains(mat_id.as_str()) {
            continue;
        }
        let idx = materials_json.len();
        materials_json.push(build_material_json(
            mat,
            unit_scale,
            &mut extensions_used,
            &mut textures,
            &mut bin,
        ));
        mat_id_to_idx.insert(mat_id.clone(), idx);
    }

    // 2. Determine which objects need nodes (visible objects + their ancestor chain)
    let needed_objects = needed_objects(scene);

    // 3. Build node array: first rigs + bones, then scene objects
    let mut nodes_json: Vec<Map<String, Value>> = Vec::new();
    let mut root_nodes: Vec<usize> = Vec::new();

    // 3a. Export Rigs & Joint Node hierarchies
    let mut rig_infos: BTreeMap<String, RigExportInfo> = BTreeMap::new();
    let mut bone_node_map: HashMap<(String, String), usize> = HashMap::new();

    for (rig_id, rig) in &scene.rigs {
        let rig_root_idx = nodes_json.len();
        let (rt, rr, rs) = trs_to_gltf(&rig.origin, unit_scale);
        let mut rig_node = Map::new();
        rig_node.insert("name".to_string(), json!(rig_id));
        write_trs_to_node(&mut rig_node, rt, rr, rs);
        nodes_json.push(rig_node);
        root_nodes.push(rig_root_idx);

        let rig_world_gltf = trs_to_mat4(rt, rr, rs);

        let mut bone_index_by_name: HashMap<String, usize> = HashMap::new();
        let mut joint_nodes: Vec<usize> = Vec::with_capacity(rig.bones.len());
        for (bi, bone) in rig.bones.iter().enumerate() {
            bone_index_by_name.insert(bone.name.clone(), bi);
            let node_idx = nodes_json.len();
            let mut bnode = Map::new();
            bnode.insert("name".to_string(), json!(bone.name));
            nodes_json.push(bnode);
            joint_nodes.push(node_idx);
            bone_node_map.insert((rig_id.clone(), bone.name.clone()), node_idx);
        }

        // Compute parent-child links (avoiding cycles)
        let mut bone_parent_idx: Vec<Option<usize>> = vec![None; rig.bones.len()];
        for (bi, bone) in rig.bones.iter().enumerate() {
            if let Some(p_name) = &bone.parent {
                if let Some(&pi) = bone_index_by_name.get(p_name) {
                    if pi != bi {
                        // Verify no cycle
                        let mut cur = Some(pi);
                        let mut cyclic = false;
                        let mut guard = 0;
                        while let Some(k) = cur {
                            if k == bi {
                                cyclic = true;
                                break;
                            }
                            guard += 1;
                            if guard > rig.bones.len() {
                                cyclic = true;
                                break;
                            }
                            cur = rig.bones[k]
                                .parent
                                .as_ref()
                                .and_then(|pn| bone_index_by_name.get(pn).copied());
                        }
                        if !cyclic {
                            bone_parent_idx[bi] = Some(pi);
                        }
                    }
                }
            }
        }

        let mut children_by_node: HashMap<usize, Vec<usize>> = HashMap::new();
        let mut local_mats: Vec<Mat4> = vec![Mat4::IDENTITY; rig.bones.len()];

        for (bi, bone) in rig.bones.iter().enumerate() {
            let b_node = joint_nodes[bi];
            let local_head_hb = if let Some(pi) = bone_parent_idx[bi] {
                let ph = rig.bones[pi].head;
                children_by_node.entry(joint_nodes[pi]).or_default().push(b_node);
                [bone.head[0] - ph[0], bone.head[1] - ph[1], bone.head[2] - ph[2]]
            } else {
                children_by_node.entry(rig_root_idx).or_default().push(b_node);
                bone.head
            };
            let local_head_gltf = z_to_y(local_head_hb);
            let t = [
                local_head_gltf[0] * unit_scale,
                local_head_gltf[1] * unit_scale,
                local_head_gltf[2] * unit_scale,
            ];
            write_trs_to_node(&mut nodes_json[b_node], t, [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0]);
            local_mats[bi] = Mat4::from_translation(Vec3::from_array(t));
        }

        for (p_node, ch) in children_by_node {
            nodes_json[p_node].insert("children".to_string(), json!(ch));
        }

        // Compute world bind matrices for all bones
        let mut bone_world_gltf: Vec<Option<Mat4>> = vec![None; rig.bones.len()];
        fn resolve_bone_world(
            bi: usize,
            parent_idx: &[Option<usize>],
            local_mats: &[Mat4],
            rig_world: &Mat4,
            cache: &mut [Option<Mat4>],
        ) -> Mat4 {
            if let Some(m) = cache[bi] {
                return m;
            }
            let parent_m = match parent_idx[bi] {
                Some(pi) => resolve_bone_world(pi, parent_idx, local_mats, rig_world, cache),
                None => *rig_world,
            };
            let m = parent_m.mul(&local_mats[bi]);
            cache[bi] = Some(m);
            m
        }
        let mut resolved_worlds = Vec::with_capacity(rig.bones.len());
        for bi in 0..rig.bones.len() {
            resolved_worlds.push(resolve_bone_world(
                bi,
                &bone_parent_idx,
                &local_mats,
                &rig_world_gltf,
                &mut bone_world_gltf,
            ));
        }

        rig_infos.insert(
            rig_id.clone(),
            RigExportInfo {
                root_node: rig_root_idx,
                joint_nodes,
                bone_world_gltf: resolved_worlds,
                bone_index_by_name,
            },
        );
    }

    // 4. Mesh deduplication caches & Skins
    let mut base_geom_cache: HashMap<String, BaseGeomAccessors> = HashMap::new();
    let mut skin_attr_cache: HashMap<(String, String, [i64; 16]), (usize, usize)> = HashMap::new();
    let mut meshes_json: Vec<Value> = Vec::new();
    // Deduplicate glTF mesh entries by (mesh_id, material_idx, optional skin_attr_accessors)
    let mut gltf_mesh_cache: HashMap<(String, Option<usize>, Option<(usize, usize)>), usize> = HashMap::new();

    let mut skins_json: Vec<Value> = Vec::new();
    let mut skin_cache: HashMap<(String, [i64; 16]), usize> = HashMap::new();

    // Helper closure-style function to get or upload base geometry accessors (O(V) sharing)
    let mut get_or_upload_base_geom = |mesh_id: &str, bin: &mut BinBuilder| -> Option<BaseGeomAccessors> {
        if let Some(&cached) = base_geom_cache.get(mesh_id) {
            return Some(cached);
        }
        let mesh = mesh_for(mesh_id)?;
        if mesh.positions.is_empty() || mesh.indices.is_empty() {
            return None;
        }
        let temp_mesh_normals;
        let normals_slice: &[[f64; 3]] = if mesh.normals.len() == mesh.positions.len() {
            &mesh.normals
        } else {
            let mut cloned = mesh.clone();
            cloned.compute_normals(cloned.smooth_angle_deg.max(30.0));
            temp_mesh_normals = cloned.normals;
            &temp_mesh_normals
        };

        let positions_gltf: Vec<[f32; 3]> = mesh
            .positions
            .iter()
            .map(|&p| {
                let g = z_to_y(p);
                [
                    (g[0] * unit_scale) as f32,
                    (g[1] * unit_scale) as f32,
                    (g[2] * unit_scale) as f32,
                ]
            })
            .collect();

        let normals_gltf: Vec<[f32; 3]> = normals_slice
            .iter()
            .map(|&n| {
                let g = z_to_y(n);
                let v = Vec3::from_array(g).normalized();
                if v.length_sq() > 1e-12 {
                    [v.x as f32, v.y as f32, v.z as f32]
                } else {
                    [0.0, 1.0, 0.0]
                }
            })
            .collect();

        let pos_acc = bin.push_f32_vec3(&positions_gltf, Some(TARGET_ARRAY_BUFFER), true);
        let norm_acc = bin.push_f32_vec3(&normals_gltf, Some(TARGET_ARRAY_BUFFER), false);
        let uv_acc = if mesh.uvs.len() == mesh.positions.len() {
            let uvs_f32: Vec<[f32; 2]> = mesh.uvs.iter().map(|&uv| [uv[0] as f32, uv[1] as f32]).collect();
            Some(bin.push_f32_vec2(&uvs_f32, Some(TARGET_ARRAY_BUFFER)))
        } else {
            None
        };
        let uv1_acc = if mesh.extra_uvs.len() == mesh.positions.len() && !mesh.positions.is_empty() {
            let uvs_f32: Vec<[f32; 2]> = mesh.extra_uvs.iter().map(|&uv| [uv[0] as f32, uv[1] as f32]).collect();
            Some(bin.push_f32_vec2(&uvs_f32, Some(TARGET_ARRAY_BUFFER)))
        } else {
            None
        };
        let idx_acc = bin.push_indices(&mesh.indices, mesh.positions.len());

        let accs = BaseGeomAccessors {
            position: pos_acc,
            normal: norm_acc,
            texcoord: uv_acc,
            texcoord1: uv1_acc,
            indices: idx_acc,
        };
        base_geom_cache.insert(mesh_id.to_string(), accs);
        Some(accs)
    };

    // 5. Allocate object nodes
    let mut obj_node_map: HashMap<String, usize> = HashMap::new();
    let ordered_obj_ids: Vec<String> = scene
        .objects
        .keys()
        .filter(|id| needed_objects.contains(*id))
        .cloned()
        .collect();

    for obj_id in &ordered_obj_ids {
        let node_idx = nodes_json.len();
        let mut node = Map::new();
        node.insert("name".to_string(), json!(obj_id));
        nodes_json.push(node);
        obj_node_map.insert(obj_id.clone(), node_idx);
    }

    // Track children added to existing nodes (objects or bones)
    let mut extra_children: HashMap<usize, Vec<usize>> = HashMap::new();

    for obj_id in &ordered_obj_ids {
        let obj = &scene.objects[obj_id];
        let node_idx = obj_node_map[obj_id];

        // Resolve material index if object is visible and has a mesh
        let mat_idx = if obj.visible && used_materials.contains(obj.material_id.as_str()) {
            if let Some(&idx) = mat_id_to_idx.get(&obj.material_id) {
                Some(idx)
            } else if !obj.material_id.is_empty() {
                let fallback = Material::preset(&obj.material_id);
                let idx = materials_json.len();
                materials_json.push(build_material_json(
                    &fallback,
                    unit_scale,
                    &mut extensions_used,
                    &mut textures,
                    &mut bin,
                ));
                mat_id_to_idx.insert(obj.material_id.clone(), idx);
                Some(idx)
            } else {
                None
            }
        } else {
            None
        };

        // Determine attachment mode
        enum AttachMode {
            Standard,
            RigidBone { bone_node: usize, bone_world_gltf: Mat4 },
            SmoothSkin { rig_id: String },
        }

        let attach_mode = if let Some(ra) = &obj.rig_attach {
            if let Some(rinfo) = rig_infos.get(&ra.rig_id) {
                if let Some(bname) = &ra.bone_name {
                    if let Some(&bi) = rinfo.bone_index_by_name.get(bname) {
                        AttachMode::RigidBone {
                            bone_node: rinfo.joint_nodes[bi],
                            bone_world_gltf: rinfo.bone_world_gltf[bi],
                        }
                    } else {
                        AttachMode::Standard
                    }
                } else if !rinfo.joint_nodes.is_empty() {
                    AttachMode::SmoothSkin {
                        rig_id: ra.rig_id.clone(),
                    }
                } else {
                    AttachMode::Standard
                }
            } else {
                AttachMode::Standard
            }
        } else {
            AttachMode::Standard
        };

        let mut skin_attr_accs: Option<(usize, usize)> = None;
        let mut skin_idx_for_node: Option<usize> = None;

        match &attach_mode {
            AttachMode::Standard => {
                let (t, r, s) = trs_to_gltf(&start_pose(scene, obj_id, &obj.transform), unit_scale);
                write_trs_to_node(&mut nodes_json[node_idx], t, r, s);

                // Wire parent if valid and acyclic
                let parent_node = obj.parent.as_ref().and_then(|pid| {
                    if pid == obj_id {
                        return None;
                    }
                    // Cycle check
                    let mut cur = Some(pid.as_str());
                    let mut guard = 0;
                    while let Some(c) = cur {
                        if c == obj_id {
                            return None;
                        }
                        guard += 1;
                        if guard > scene.objects.len() {
                            return None;
                        }
                        cur = scene.objects.get(c).and_then(|o| o.parent.as_deref());
                    }
                    obj_node_map.get(pid).copied()
                });

                if let Some(p_node) = parent_node {
                    extra_children.entry(p_node).or_default().push(node_idx);
                } else {
                    root_nodes.push(node_idx);
                }
            }
            AttachMode::RigidBone {
                bone_node,
                bone_world_gltf,
            } => {
                let obj_world_hb = object_world_matrix(scene, obj_id);
                let obj_world_gltf = mat4_hb_to_gltf(&obj_world_hb, unit_scale);
                let bone_inv = bone_world_gltf.inverse().unwrap_or(Mat4::IDENTITY);
                let local_gltf = bone_inv.mul(&obj_world_gltf);
                let (t, r, s) = decompose_mat4(&local_gltf);
                write_trs_to_node(&mut nodes_json[node_idx], t, r, s);
                extra_children.entry(*bone_node).or_default().push(node_idx);
            }
            AttachMode::SmoothSkin { rig_id } => {
                // Skinned mesh node lives at scene root with identity TRS; bind transform baked into IBM
                root_nodes.push(node_idx);

                let obj_world_hb = object_world_matrix(scene, obj_id);
                let obj_world_gltf = mat4_hb_to_gltf(&obj_world_hb, unit_scale);
                let mat_key = mat4_quantized_key(&obj_world_gltf);

                let rinfo = &rig_infos[rig_id];
                let skin_idx = *skin_cache.entry((rig_id.clone(), mat_key)).or_insert_with(|| {
                    let ibms: Vec<Mat4> = rinfo
                        .bone_world_gltf
                        .iter()
                        .map(|bw| bw.inverse().unwrap_or(Mat4::IDENTITY).mul(&obj_world_gltf))
                        .collect();
                    let ibm_acc = bin.push_f32_mat4(&ibms);
                    let s_idx = skins_json.len();
                    skins_json.push(json!({
                        "name": format!("{}_skin", rig_id),
                        "skeleton": rinfo.root_node,
                        "joints": rinfo.joint_nodes,
                        "inverseBindMatrices": ibm_acc,
                    }));
                    s_idx
                });
                skin_idx_for_node = Some(skin_idx);

                if obj.visible {
                    if let Some(mesh) = mesh_for(&obj.mesh_id) {
                        if !mesh.positions.is_empty() && !mesh.indices.is_empty() {
                            let rig = &scene.rigs[rig_id];
                            let attr_key = if mesh.skin_joints.len() == mesh.positions.len()
                                && mesh.skin_weights.len() == mesh.positions.len()
                            {
                                (obj.mesh_id.clone(), rig_id.clone(), [0i64; 16])
                            } else {
                                (obj.mesh_id.clone(), rig_id.clone(), mat_key)
                            };
                            let accs = *skin_attr_cache.entry(attr_key).or_insert_with(|| {
                                let (j, w) = compute_smooth_skin_weights(mesh, &obj_world_hb, rig);
                                let j_acc = bin.push_u16_vec4(&j, Some(TARGET_ARRAY_BUFFER));
                                let w_acc = bin.push_f32_vec4(&w, Some(TARGET_ARRAY_BUFFER));
                                (j_acc, w_acc)
                            });
                            skin_attr_accs = Some(accs);
                        }
                    }
                }
            }
        }

        // Attach mesh primitive (deduplicated O(V)!)
        if obj.visible {
            if let Some(base_accs) = get_or_upload_base_geom(&obj.mesh_id, &mut bin) {
                let mesh_cache_key = (obj.mesh_id.clone(), mat_idx, skin_attr_accs);
                let gltf_mesh_idx = *gltf_mesh_cache.entry(mesh_cache_key).or_insert_with(|| {
                    let mut attrs = Map::new();
                    attrs.insert("POSITION".to_string(), json!(base_accs.position));
                    attrs.insert("NORMAL".to_string(), json!(base_accs.normal));
                    if let Some(uv) = base_accs.texcoord {
                        attrs.insert("TEXCOORD_0".to_string(), json!(uv));
                    }
                    if let Some(uv) = base_accs.texcoord1 {
                        attrs.insert("TEXCOORD_1".to_string(), json!(uv));
                    }
                    if let Some((j_acc, w_acc)) = skin_attr_accs {
                        attrs.insert("JOINTS_0".to_string(), json!(j_acc));
                        attrs.insert("WEIGHTS_0".to_string(), json!(w_acc));
                    }

                    let mut prim = Map::new();
                    prim.insert("attributes".to_string(), Value::Object(attrs));
                    prim.insert("indices".to_string(), json!(base_accs.indices));
                    if let Some(mi) = mat_idx {
                        prim.insert("material".to_string(), json!(mi));
                    }

                    let idx = meshes_json.len();
                    meshes_json.push(json!({
                        "name": obj.mesh_id,
                        "primitives": [Value::Object(prim)]
                    }));
                    idx
                });

                nodes_json[node_idx].insert("mesh".to_string(), json!(gltf_mesh_idx));
                if let Some(s_idx) = skin_idx_for_node {
                    nodes_json[node_idx].insert("skin".to_string(), json!(s_idx));
                }
            }
        }
    }

    // Merge extra_children into node "children" arrays
    for (p_node, mut ch) in extra_children {
        if let Some(Value::Array(existing)) = nodes_json[p_node].get_mut("children") {
            for c in ch.drain(..) {
                existing.push(json!(c));
            }
        } else {
            nodes_json[p_node].insert("children".to_string(), json!(ch));
        }
    }

    // 6. Export Animations
    let mut anim_samplers: Vec<Value> = Vec::new();
    let mut anim_channels: Vec<Value> = Vec::new();
    let fps = if scene.timeline.fps > 0.0 {
        scene.timeline.fps
    } else {
        30.0
    };

    for track in &scene.animations {
        if track.keyframes.is_empty() {
            continue;
        }
        let (target_node, path_str, is_rot, is_trans, is_scale) = match &track.channel {
            AnimChannel::Translation => match obj_node_map.get(&track.target_id) {
                Some(&n) => (n, "translation", false, true, false),
                None => continue,
            },
            AnimChannel::RotationDeg => match obj_node_map.get(&track.target_id) {
                Some(&n) => (n, "rotation", true, false, false),
                None => continue,
            },
            AnimChannel::Scale => match obj_node_map.get(&track.target_id) {
                Some(&n) => (n, "scale", false, false, true),
                None => continue,
            },
            AnimChannel::BoneRotDeg { bone } => match bone_node_map.get(&(track.target_id.clone(), bone.clone())) {
                Some(&n) => (n, "rotation", true, false, false),
                None => continue,
            },
            _ => continue,
        };

        // Sort & deduplicate keyframes by frame
        let mut sorted_kfs = track.keyframes.clone();
        sorted_kfs.sort_by(|a, b| a.frame.partial_cmp(&b.frame).unwrap_or(std::cmp::Ordering::Equal));
        let mut kfs = Vec::with_capacity(sorted_kfs.len());
        for kf in sorted_kfs {
            if let Some(last) = kfs.last_mut() {
                let last_kf: &mut neoblender_ir::Keyframe = last;
                if (kf.frame - last_kf.frame).abs() < 1e-6 {
                    *last_kf = kf;
                    continue;
                }
            }
            kfs.push(kf);
        }

        let clean_track = AnimTrack {
            target_id: track.target_id.clone(),
            channel: track.channel.clone(),
            keyframes: kfs.clone(),
        };

        let all_step = kfs.len() > 1 && kfs[..kfs.len() - 1].iter().all(|k| matches!(k.easing, Easing::Step));
        let all_linear = kfs.len() <= 1 || kfs[..kfs.len() - 1].iter().all(|k| matches!(k.easing, Easing::Linear));

        let large_rot_jump = is_rot
            && kfs.windows(2).any(|w| {
                let dx = (w[1].value[0] - w[0].value[0]).abs();
                let dy = (w[1].value[1] - w[0].value[1]).abs();
                let dz = (w[1].value[2] - w[0].value[2]).abs();
                dx.max(dy).max(dz) > 60.0
            });

        let (interp_str, sample_frames_vals): (&str, Vec<(f64, [f64; 3])>) = if all_step {
            ("STEP", kfs.iter().map(|k| (k.frame.max(0.0), k.value)).collect())
        } else if all_linear && !large_rot_jump {
            ("LINEAR", kfs.iter().map(|k| (k.frame.max(0.0), k.value)).collect())
        } else {
            // Resample eased / large-rotation tracks densely into LINEAR keyframes
            let mut pts: Vec<(f64, [f64; 3])> = Vec::new();
            for w in kfs.windows(2) {
                let f0 = w[0].frame.max(0.0);
                let f1 = w[1].frame.max(0.0);
                let span = (f1 - f0).max(0.0);
                let max_angle_delta = if is_rot {
                    (w[1].value[0] - w[0].value[0])
                        .abs()
                        .max((w[1].value[1] - w[0].value[1]).abs())
                        .max((w[1].value[2] - w[0].value[2]).abs())
                } else {
                    0.0
                };
                let steps_by_frame = span.ceil().max(1.0) as usize;
                let steps_by_angle = (max_angle_delta / 25.0).ceil().max(1.0) as usize;
                let min_curve_steps = if matches!(w[0].easing, Easing::Linear) { 1 } else { 8 };
                let steps = steps_by_frame.max(steps_by_angle).max(min_curve_steps).min(240);
                for s in 0..steps {
                    let u = s as f64 / steps as f64;
                    let f = f0 + span * u;
                    if let Some(v) = clean_track.sample(f) {
                        pts.push((f, v));
                    }
                }
            }
            if let Some(last) = kfs.last() {
                pts.push((last.frame.max(0.0), last.value));
            }
            ("LINEAR", pts)
        };

        // Deduplicate any samples whose f32 timestamps collide to guarantee strict monotonicity
        let mut dedup_samples: Vec<(f32, [f64; 3])> = Vec::with_capacity(sample_frames_vals.len());
        for (f, v) in sample_frames_vals {
            let t = (f / fps) as f32;
            if let Some(last) = dedup_samples.last_mut() {
                if t <= last.0 {
                    last.1 = v;
                    continue;
                }
            }
            dedup_samples.push((t, v));
        }

        if dedup_samples.is_empty() {
            continue;
        }

        let times: Vec<f32> = dedup_samples.iter().map(|(t, _)| *t).collect();
        let input_acc = bin.push_f32_scalar(&times, true);

        let output_acc = if is_trans {
            let vals: Vec<[f32; 3]> = dedup_samples
                .iter()
                .map(|(_, v)| {
                    let g = z_to_y(*v);
                    [
                        (g[0] * unit_scale) as f32,
                        (g[1] * unit_scale) as f32,
                        (g[2] * unit_scale) as f32,
                    ]
                })
                .collect();
            bin.push_f32_vec3(&vals, None, false)
        } else if is_scale {
            let vals: Vec<[f32; 3]> = dedup_samples
                .iter()
                .map(|(_, v)| {
                    let g = scale_z_to_y(*v);
                    [g[0] as f32, g[1] as f32, g[2] as f32]
                })
                .collect();
            bin.push_f32_vec3(&vals, None, false)
        } else if is_rot {
            let mut vals: Vec<[f32; 4]> = Vec::with_capacity(dedup_samples.len());
            let mut prev_q: Option<[f64; 4]> = None;
            for (_, v) in &dedup_samples {
                let mut q = quat_z_to_y(Quat::from_euler_xyz_deg(*v));
                if let Some(pq) = prev_q {
                    let dot = pq[0] * q[0] + pq[1] * q[1] + pq[2] * q[2] + pq[3] * q[3];
                    if dot < 0.0 {
                        q = [-q[0], -q[1], -q[2], -q[3]];
                    }
                }
                prev_q = Some(q);
                vals.push([q[0] as f32, q[1] as f32, q[2] as f32, q[3] as f32]);
            }
            bin.push_f32_vec4(&vals, None)
        } else {
            continue;
        };

        let sampler_idx = anim_samplers.len();
        anim_samplers.push(json!({
            "input": input_acc,
            "interpolation": interp_str,
            "output": output_acc
        }));
        anim_channels.push(json!({
            "sampler": sampler_idx,
            "target": {
                "node": target_node,
                "path": path_str
            }
        }));
    }

    // Camera nodes and sampled camera animation. NeoBlender uses a
    // horizontal sensor; 4:3 is the standard default viewport aspect.
    let mut cameras_json = Vec::new();
    for camera in &scene.cameras {
        let idx = nodes_json.len();
        let sample = |f: f64| {
            let mut p = camera.position;
            let mut t = camera.target;
            for track in scene.animations.iter().filter(|tr| tr.target_id == camera.id) {
                if let Some(v) = track.sample(f) {
                    match track.channel {
                        AnimChannel::CameraPos => p = v,
                        AnimChannel::CameraTarget => t = v,
                        _ => {}
                    }
                }
            }
            (z_to_y(p).map(|v| v * unit_scale), view_pose(p, t, camera.up))
        };
        let (p, q) = sample(scene.timeline.start_frame as f64);
        let mut node = Map::new();
        node.insert("name".into(), json!(camera.id));
        node.insert("camera".into(), json!(cameras_json.len()));
        write_trs_to_node(&mut node, p, q, [1.0; 3]);
        let projection = if let Some(&[aspect, near, far]) = camera_specs.get(&camera.id) {
            if !aspect.is_finite()
                || aspect < 1.0
                || !near.is_finite()
                || near <= 0.0
                || !far.is_finite()
                || far <= near
            {
                return Err("invalid source camera projection".into());
            }
            json!({"aspectRatio":aspect,"yfov":camera.fov_y_rad(aspect),"znear":near,"zfar":far})
        } else {
            json!({"yfov":camera.fov_y_rad(4.0/3.0),"znear":0.01,"zfar":1000.0})
        };
        cameras_json.push(json!({"name":camera.id,"type":"perspective","perspective":projection}));
        nodes_json.push(node);
        root_nodes.push(idx);
        if scene.timeline.is_animated()
            && scene.animations.iter().any(|tr| {
                tr.target_id == camera.id && matches!(tr.channel, AnimChannel::CameraPos | AnimChannel::CameraTarget)
            })
        {
            let mut times = Vec::new();
            let mut translations = Vec::new();
            let mut rotations = Vec::new();
            for f in scene.timeline.start_frame..=scene.timeline.end_frame {
                let (p, mut q) = sample(f as f64);
                if let Some(prev) = rotations.last() {
                    let prev: &[f32; 4] = prev;
                    if (0..4).map(|i| prev[i] as f64 * q[i]).sum::<f64>() < 0.0 {
                        q = q.map(|v| -v);
                    }
                }
                times.push((f - scene.timeline.start_frame) as f32 / scene.timeline.fps.max(1.0) as f32);
                translations.push(p.map(|v| v as f32));
                rotations.push(q.map(|v| v as f32));
            }
            let time = bin.push_f32_scalar(&times, true);
            let pos = bin.push_f32_vec3(&translations, None, false);
            let rot = bin.push_f32_vec4(&rotations, None);
            for (path, output) in [("translation", pos), ("rotation", rot)] {
                let sampler = anim_samplers.len();
                anim_samplers.push(json!({"input":time,"output":output,"interpolation":"LINEAR"}));
                anim_channels.push(json!({"sampler":sampler,"target":{"node":idx,"path":path}}));
            }
        }
    }
    // KHR_lights_punctual cannot carry finite area emitters or angular sun
    // radii. Approximate area lights by a point source with the same power.
    let mut lights_json = Vec::new();
    for light in &scene.lights {
        let (position, target, kind, intensity, spot) = match light.kind {
            LightKind::Sun { direction, .. } => ([0.0; 3], direction, "directional", light.energy as f64, None),
            LightKind::Point { position, .. } | LightKind::Area { position, .. } => (
                position,
                [0.0; 3],
                "point",
                light.energy as f64 / (4.0 * std::f64::consts::PI),
                None,
            ),
            LightKind::Spot {
                position,
                target,
                spot_deg,
                blend,
            } => {
                let outer = (spot_deg.to_radians() * 0.5).clamp(0.001, std::f64::consts::FRAC_PI_2);
                (
                    position,
                    target,
                    "spot",
                    light.energy as f64 / std::f64::consts::PI,
                    Some(json!({"innerConeAngle":outer*(1.0-blend.clamp(0.001,1.0)), "outerConeAngle":outer})),
                )
            }
        };
        let mut spec = json!({"name":light.id,"type":kind,"color":light.color,"intensity":intensity.max(0.0)});
        if let Some(spot) = spot {
            spec["spot"] = spot;
        }
        let mut node = Map::new();
        node.insert("name".into(), json!(light.id));
        node.insert(
            "extensions".into(),
            json!({"KHR_lights_punctual":{"light":lights_json.len()}}),
        );
        let q = if kind == "point" {
            [0.0, 0.0, 0.0, 1.0]
        } else {
            view_pose(position, target, [0.0, 0.0, 1.0])
        };
        write_trs_to_node(&mut node, z_to_y(position).map(|v| v * unit_scale), q, [1.0; 3]);
        root_nodes.push(nodes_json.len());
        nodes_json.push(node);
        lights_json.push(spec);
    }
    if !lights_json.is_empty() {
        extensions_used.insert("KHR_lights_punctual".into());
    }

    // 7. Assemble root glTF JSON
    bin.align4();
    let mut gltf = Map::new();
    gltf.insert(
        "asset".to_string(),
        json!({
            "version": "2.0",
            "generator": "NeoBlender neoblender-export"
        }),
    );
    if !extensions_used.is_empty() {
        let exts_vec: Vec<String> = extensions_used.into_iter().collect();
        gltf.insert("extensionsUsed".to_string(), json!(exts_vec));
    }
    gltf.insert("scene".to_string(), json!(0));
    gltf.insert(
        "scenes".to_string(),
        json!([{
            "name": "Scene",
            "nodes": root_nodes
        }]),
    );
    if !cameras_json.is_empty() {
        gltf.insert("cameras".into(), Value::Array(cameras_json));
    }
    if !lights_json.is_empty() {
        gltf.insert(
            "extensions".into(),
            json!({"KHR_lights_punctual":{"lights":lights_json}}),
        );
    }
    if !nodes_json.is_empty() {
        let nodes_val: Vec<Value> = nodes_json.into_iter().map(Value::Object).collect();
        gltf.insert("nodes".to_string(), Value::Array(nodes_val));
    }
    if !meshes_json.is_empty() {
        gltf.insert("meshes".to_string(), Value::Array(meshes_json));
    }
    if !materials_json.is_empty() {
        gltf.insert("materials".to_string(), Value::Array(materials_json));
    }
    if let Some(e) = textures.error {
        return Err(e);
    }
    if !textures.textures.is_empty() {
        gltf.insert("images".to_string(), Value::Array(textures.images));
        gltf.insert("samplers".to_string(), Value::Array(textures.samplers));
        gltf.insert("textures".to_string(), Value::Array(textures.textures));
    }
    if !skins_json.is_empty() {
        gltf.insert("skins".to_string(), Value::Array(skins_json));
    }
    if !anim_channels.is_empty() {
        gltf.insert(
            "animations".to_string(),
            json!([{
                "name": "Timeline",
                "samplers": anim_samplers,
                "channels": anim_channels
            }]),
        );
    }
    if !bin.accessors.is_empty() {
        gltf.insert("accessors".to_string(), Value::Array(bin.accessors));
    }
    if !bin.buffer_views.is_empty() {
        gltf.insert("bufferViews".to_string(), Value::Array(bin.buffer_views));
    }
    if !bin.data.is_empty() {
        gltf.insert("buffers".to_string(), json!([{ "byteLength": bin.data.len() }]));
    }

    let mut json_bytes =
        serde_json::to_vec(&Value::Object(gltf)).map_err(|e| format!("Failed to serialize glTF JSON: {}", e))?;
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(0x20); // JSON chunk padded with ASCII spaces
    }

    let has_bin = !bin.data.is_empty();
    let total_len = 12 + 8 + json_bytes.len() + if has_bin { 8 + bin.data.len() } else { 0 };

    let mut out = Vec::with_capacity(total_len);
    // GLB Header
    out.extend_from_slice(&GLB_MAGIC.to_le_bytes());
    out.extend_from_slice(&GLB_VERSION.to_le_bytes());
    out.extend_from_slice(&(total_len as u32).to_le_bytes());
    // JSON Chunk
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&CHUNK_JSON.to_le_bytes());
    out.extend_from_slice(&json_bytes);
    // BIN Chunk
    if has_bin {
        out.extend_from_slice(&(bin.data.len() as u32).to_le_bytes());
        out.extend_from_slice(&CHUNK_BIN.to_le_bytes());
        out.extend_from_slice(&bin.data);
    }

    Ok(out)
}

/// Export a NeoBlender `Scene` to a `.glb` file on disk, returning its byte size.
pub fn export_glb(scene: &Scene, out_path: &Path) -> Result<usize, String> {
    export_glb_with_camera_specs(scene, out_path, &BTreeMap::new())
}

/// Export GLB with optional source camera projection metadata (aspect, near and far).
pub fn export_glb_with_camera_specs(
    scene: &Scene,
    out_path: &Path,
    camera_specs: &BTreeMap<String, [f64; 3]>,
) -> Result<usize, String> {
    let bytes = export_glb_bytes_with_camera_specs(scene, camera_specs)?;
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create directory {}: {}", parent.display(), e))?;
        }
    }
    std::fs::write(out_path, &bytes).map_err(|e| format!("Failed to write GLB {}: {}", out_path.display(), e))?;
    Ok(bytes.len())
}

// ============================================================================
// glTF 2.0 import (see `gltf_import` for the full asset importer)
// ============================================================================

pub(crate) fn node_local_mat4(node: &Value) -> Mat4 {
    if let Some(arr) = node.get("matrix").and_then(|v| v.as_array()) {
        if arr.len() == 16 {
            let mut cols = [[0.0f64; 4]; 4];
            for c in 0..4 {
                for r in 0..4 {
                    cols[c][r] = arr[c * 4 + r].as_f64().unwrap_or(if c == r { 1.0 } else { 0.0 });
                }
            }
            return Mat4 { cols };
        }
    }
    let t = node
        .get("translation")
        .and_then(|v| v.as_array())
        .filter(|a| a.len() == 3)
        .map(|a| {
            [
                a[0].as_f64().unwrap_or(0.0),
                a[1].as_f64().unwrap_or(0.0),
                a[2].as_f64().unwrap_or(0.0),
            ]
        })
        .unwrap_or([0.0, 0.0, 0.0]);
    let r = node
        .get("rotation")
        .and_then(|v| v.as_array())
        .filter(|a| a.len() == 4)
        .map(|a| {
            [
                a[0].as_f64().unwrap_or(0.0),
                a[1].as_f64().unwrap_or(0.0),
                a[2].as_f64().unwrap_or(0.0),
                a[3].as_f64().unwrap_or(1.0),
            ]
        })
        .unwrap_or([0.0, 0.0, 0.0, 1.0]);
    let s = node
        .get("scale")
        .and_then(|v| v.as_array())
        .filter(|a| a.len() == 3)
        .map(|a| {
            [
                a[0].as_f64().unwrap_or(1.0),
                a[1].as_f64().unwrap_or(1.0),
                a[2].as_f64().unwrap_or(1.0),
            ]
        })
        .unwrap_or([1.0, 1.0, 1.0]);

    trs_to_mat4(t, r, s)
}

pub(crate) fn mat4_det3(m: &Mat4) -> f64 {
    let c0 = Vec3::new(m.cols[0][0], m.cols[0][1], m.cols[0][2]);
    let c1 = Vec3::new(m.cols[1][0], m.cols[1][1], m.cols[1][2]);
    let c2 = Vec3::new(m.cols[2][0], m.cols[2][1], m.cols[2][2]);
    c0.dot(c1.cross(c2))
}

/// Pure-Rust `.glb` parser from raw bytes into one merged NeoBlender Z-up `TriMesh` (geometry only; use
/// [`crate::gltf_import::import_gltf_asset_bytes`] for parts with their materials and textures).
pub fn import_glb_bytes(bytes: &[u8]) -> Result<TriMesh, String> {
    crate::gltf_import::import_merged_mesh(bytes, None)
}

/// Pure-Rust `.glb` / `.gltf` importer from a file path into one merged NeoBlender Z-up `TriMesh`.
pub fn import_glb(path: &Path) -> Result<TriMesh, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("Failed to read GLB {}: {}", path.display(), e))?;
    let dir = path
        .parent()
        .map(|d| if d.as_os_str().is_empty() { Path::new(".") } else { d });
    crate::gltf_import::import_merged_mesh(&bytes, dir)
}
