//! glTF 2.0 importer for `.glb` and `.gltf` (external `.bin` buffers, relative image files, `data:` URIs).
//!
//! Geometry is kept as one part per (mesh, material) in NeoBlender's Z-up frame, with node transforms, morph
//! targets at their default weights and the skin's current pose baked in, and the authored normals kept as they
//! are ([`TriMesh::source_normals`]). Materials map onto [`Material`] / [`MaterialMaps`]: metallic-roughness
//! factors and textures, normal map (+scale), emissive (+`KHR_materials_emissive_strength`), occlusion, alpha
//! mode / cutoff, `KHR_texture_transform`, `TEXCOORD_1`, and `KHR_materials_transmission` / `_ior` /
//! `_clearcoat` / `_volume` / `_specular` / `_unlit` where `Material` has a field. `KHR_mesh_quantization` and
//! sparse accessors are read. Embedded images are written once to the cache (`<cache>/textures/`, named by
//! content) so every renderer and exporter reads them by path. Everything that is not imported is reported in
//! [`ImportedAsset::warnings`]; extensions that change the geometry and cannot be read (Draco, meshopt) are
//! errors when the file requires them.
//!
//! Downloaded assets are untrusted: every offset and count is bounds-checked, element counts are capped, and
//! URIs must be `data:` or relative paths that stay inside the asset's folder.

use crate::glb::{mat4_det3, node_local_mat4, procedural, y_to_z};
use neoblender_ir::{ImageMap, Mat4, Material, MaterialMaps, TriMesh, Vec3};
use serde_json::Value;
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::path::{Component, Path, PathBuf};

mod inspection;
mod motion;
pub use inspection::{inspect_glb, GlbInspection, InspectedNode};
pub use motion::{read_back_glb, MotionCheck};

const GLB_MAGIC: u32 = 0x4654_6C67; // "glTF"
const CHUNK_JSON: u32 = 0x4E4F_534A; // "JSON"
const CHUNK_BIN: u32 = 0x004E_4942; // "BIN\0"

/// Largest accessor (elements) accepted from an untrusted file: 64 M vertices / indices.
const MAX_ELEMENTS: usize = 1 << 26;

/// Extensions whose content is imported (or that need no action).
const SUPPORTED_EXTENSIONS: &[&str] = &[
    "KHR_texture_transform",
    "KHR_materials_emissive_strength",
    "KHR_mesh_quantization",
    "KHR_materials_transmission",
    "KHR_materials_ior",
    "KHR_materials_clearcoat",
    "KHR_materials_volume",
    "KHR_materials_specular",
    "KHR_materials_anisotropy",
    "KHR_materials_unlit",
    // Metadata only.
    "KHR_xmp_json_ld",
    "KHR_xmp",
];

/// Texture formats NeoBlender cannot decode: never fatal, the textures fall back to the material factors.
const IMAGE_EXTENSIONS: &[(&str, &str)] = &[
    ("EXT_texture_webp", "WebP"),
    ("KHR_texture_basisu", "KTX2 / Basis Universal"),
    ("MSFT_texture_dds", "DDS"),
    ("EXT_texture_avif", "AVIF"),
];

/// One imported (mesh, material) part.
#[derive(Debug, Clone)]
pub struct ImportedPart {
    /// Mesh name (node name / `mesh<i>` when unnamed), plus `_<material>` when the mesh has several materials.
    pub name: String,
    /// NeoBlender Z-up world-space geometry (meters), authored normals, `TEXCOORD_0` (+ `TEXCOORD_1` as
    /// `extra_uvs`).
    pub mesh: TriMesh,
    /// Index into [`ImportedAsset::materials`]; `None` for primitives without a material.
    pub material: Option<usize>,
}

/// An imported asset: parts, the materials they use, and what was not imported.
#[derive(Debug, Clone, Default)]
pub struct ImportedAsset {
    pub parts: Vec<ImportedPart>,
    pub materials: Vec<Material>,
    pub warnings: Vec<String>,
    /// The file's named nodes / objects and where their triangles went (instances of one mesh share a part).
    pub nodes: Vec<ImportedNode>,
}

/// One node of the file (glTF: every node of the scene, in traversal order; OBJ: each `o` object, else each `g`
/// group) and the triangles it contributed.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ImportedNode {
    /// Node name (`node<i>` when unnamed), or the OBJ object / group name.
    pub name: String,
    /// (index into [`ImportedAsset::parts`], triangle range in that part's mesh), in file order; empty for nodes
    /// without triangles (glTF groups, joints, cameras, lights).
    pub tris: Vec<(usize, std::ops::Range<usize>)>,
}

impl ImportedAsset {
    /// All parts concatenated into one mesh (part order), with the part index of every triangle.
    pub fn merged(&self) -> (TriMesh, Vec<u32>) {
        self.merge_ordered(self.parts.iter().enumerate())
    }

    /// Merge in stable, first-seen material order. Return the new part ID
    /// for each triangle and the material slot (or default) of each part.
    /// Procedural parts with local mappings remain distinct, even when
    /// referring to the same material. The original node ranges still
    /// refer to the ungrouped parts.
    pub fn merged_by_material(&self) -> (TriMesh, Vec<u32>, Vec<Option<usize>>) {
        let mut slots = Vec::new();
        let mut group_of = HashMap::new();
        let mut groups: Vec<Vec<&ImportedPart>> = Vec::new();
        for p in &self.parts {
            if p.mesh.texture_space().is_some() {
                slots.push(p.material);
                groups.push(vec![p]);
                continue;
            }
            let id = *group_of.entry(p.material).or_insert_with(|| {
                slots.push(p.material);
                groups.push(Vec::new());
                groups.len() - 1
            });
            groups[id].push(p);
        }
        // Each vertex is copied only once, even for thousands of parts
        // sharing a material. Preserve the input order inside each group.
        let ordered = groups
            .into_iter()
            .enumerate()
            .flat_map(|(i, parts)| parts.into_iter().map(move |p| (i, p)));
        let (mesh, ids) = self.merge_ordered(ordered);
        (mesh, ids, slots)
    }

    fn merge_ordered<'a>(&'a self, parts: impl Iterator<Item = (usize, &'a ImportedPart)>) -> (TriMesh, Vec<u32>) {
        let nv: usize = self.parts.iter().map(|p| p.mesh.positions.len()).sum();
        let nt: usize = self.parts.iter().map(|p| p.mesh.indices.len()).sum();
        let any_uv1 = self.parts.iter().any(|p| !p.mesh.extra_uvs.is_empty());
        let mut out = TriMesh {
            positions: Vec::with_capacity(nv),
            normals: Vec::with_capacity(nv),
            uvs: Vec::with_capacity(nv),
            extra_uvs: Vec::with_capacity(if any_uv1 { nv } else { 0 }),
            indices: Vec::with_capacity(nt),
            smooth_angle_deg: self.parts.first().map_or(180.0, |p| p.mesh.smooth_angle_deg),
            source_normals: !self.parts.is_empty(),
            ..TriMesh::default()
        };
        let mut tri_part = Vec::with_capacity(nt);
        let mapped = self.parts.iter().any(|p| p.mesh.texture_space().is_some());
        for (i, p) in parts {
            let m = &p.mesh;
            if mapped && i >= out.texture_spaces.len() {
                out.texture_spaces.resize(i + 1, m.texture_space().copied());
            }
            let base = out.positions.len() as u32;
            let n = m.positions.len();
            out.positions.extend_from_slice(&m.positions);
            if m.normals.len() == n {
                out.normals.extend_from_slice(&m.normals);
            } else {
                out.normals.extend(std::iter::repeat([0.0, 0.0, 0.0]).take(n));
            }
            out.source_normals &= m.source_normals;
            if m.uvs.len() == n {
                out.uvs.extend_from_slice(&m.uvs);
            } else {
                out.uvs.extend(std::iter::repeat([0.0, 0.0]).take(n));
            }
            if any_uv1 {
                if m.extra_uvs.len() == n {
                    out.extra_uvs.extend_from_slice(&m.extra_uvs);
                } else {
                    out.extra_uvs.extend(std::iter::repeat([0.0, 0.0]).take(n));
                }
            }
            out.indices
                .extend(m.indices.iter().map(|t| [t[0] + base, t[1] + base, t[2] + base]));
            tri_part.extend(std::iter::repeat(i as u32).take(m.indices.len()));
        }
        (out, tri_part)
    }
}

/// Import a `.glb` / `.gltf` file.
pub fn import_gltf_asset(path: &Path) -> Result<ImportedAsset, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("Failed to read glTF {}: {}", path.display(), e))?;
    let dir = path
        .parent()
        .map(|d| if d.as_os_str().is_empty() { Path::new(".") } else { d });
    import_gltf_asset_bytes(&bytes, dir).map_err(|e| format!("{}: {e}", path.display()))
}

/// Import glTF from bytes (`.glb` container or `.gltf` JSON). `base_dir` resolves relative URIs (external
/// buffers and images); without it only embedded / `data:` resources can be read.
pub fn import_gltf_asset_bytes(bytes: &[u8], base_dir: Option<&Path>) -> Result<ImportedAsset, String> {
    let mut doc = Doc::parse(bytes, base_dir)?;
    doc.check_extensions()?;
    let prims = doc.primitives()?;
    doc.build_asset(prims)
}

/// What a renderer loads from a glTF file, for device budgets: every mesh instance with its primitives' vertex and
/// triangle counts (accessor metadata only, no geometry is decoded), the images its materials sample (pixel size
/// from the image header) and the skins it uses.
#[derive(Debug, Clone, Default)]
pub struct GltfFacts {
    /// One entry per node with a mesh, in scene traversal order (a mesh drawn three times appears three times).
    pub instances: Vec<GltfInstance>,
    /// Images sampled by the materials of those instances, in first-use order.
    pub images: Vec<GltfImage>,
    /// Joint count of every skin those instances use.
    pub skin_joints: Vec<usize>,
}

/// A node with a mesh.
#[derive(Debug, Clone, Default)]
pub struct GltfInstance {
    /// Node name (`node<i>` when unnamed).
    pub node: String,
    pub primitives: Vec<GltfPrimitive>,
}

/// One primitive of a mesh instance.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GltfPrimitive {
    pub vertices: usize,
    /// 0 for points and lines.
    pub triangles: usize,
    /// Joint influences per vertex as stored: 4 per `JOINTS_n` set.
    pub influences: usize,
    pub morph_targets: usize,
    /// Its material blends (`alphaMode: BLEND`).
    pub blend: bool,
    pub double_sided: bool,
}

/// An image sampled by a material.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GltfImage {
    /// Image name, else its file name, else `image<i>`.
    pub name: String,
    /// Width and height from the PNG / JPEG header; `None` when the image cannot be read or is another format.
    pub size: Option<(u32, u32)>,
    /// Material texture slots that sample it (`baseColorTexture`, `normalTexture`, `clearcoatTexture`, ...).
    pub slots: Vec<String>,
}

/// Read [`GltfFacts`] from a `.glb` / `.gltf` (bytes as in [`import_gltf_asset_bytes`]).
pub fn gltf_facts(bytes: &[u8], base_dir: Option<&Path>) -> Result<GltfFacts, String> {
    Doc::parse(bytes, base_dir)?.facts()
}

/// Pixel size from a PNG or JPEG header.
pub(crate) fn image_size(b: &[u8]) -> Option<(u32, u32)> {
    if b.starts_with(b"\x89PNG\r\n\x1a\n") && b.get(12..16) == Some(b"IHDR") {
        return Some((u32_be(b, 16)?, u32_be(b, 20)?));
    }
    if !b.starts_with(&[0xFF, 0xD8]) {
        return None;
    }
    let mut i = 2;
    while i + 4 <= b.len() {
        if b[i] != 0xFF {
            return None;
        }
        let m = b[i + 1];
        if m == 0xFF {
            i += 1; // fill byte
            continue;
        }
        if m == 0x01 || (0xD0..=0xD8).contains(&m) {
            i += 2; // markers without a length
            continue;
        }
        if matches!(m, 0xC0..=0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF) {
            let h = u16::from_be_bytes([*b.get(i + 5)?, *b.get(i + 6)?]) as u32;
            let w = u16::from_be_bytes([*b.get(i + 7)?, *b.get(i + 8)?]) as u32;
            return Some((w, h));
        }
        if m == 0xDA || m == 0xD9 {
            return None; // scan data or end before a frame header
        }
        i += 2 + u16::from_be_bytes([b[i + 2], b[i + 3]]) as usize;
    }
    None
}

fn u32_be(b: &[u8], o: usize) -> Option<u32> {
    Some(u32::from_be_bytes(b.get(o..o.checked_add(4)?)?.try_into().ok()?))
}

/// The legacy single-mesh import (`import_glb`): every primitive merged in node order, missing normals
/// smoothed at 35 degrees and missing UVs box-projected; no materials.
pub(crate) fn import_merged_mesh(bytes: &[u8], base_dir: Option<&Path>) -> Result<TriMesh, String> {
    let mut doc = Doc::parse(bytes, base_dir)?;
    let mut merged = TriMesh {
        smooth_angle_deg: 35.0,
        ..TriMesh::default()
    };
    for p in doc.primitives()? {
        let n = p.positions.len();
        let mut m = TriMesh {
            positions: p.positions,
            normals: p.normals.unwrap_or_default(),
            uvs: p.uv0.unwrap_or_default(),
            indices: p.tris,
            smooth_angle_deg: 35.0,
            ..TriMesh::default()
        };
        if m.normals.len() != n {
            m.compute_normals(35.0);
        }
        if m.uvs.len() != n {
            m.compute_box_uvs();
        }
        if merged.positions.is_empty() {
            merged = m;
        } else {
            merged.merge(&m);
        }
    }
    Ok(merged)
}

// ---------------------------------------------------------------------------------------------
// Document, buffers, accessors
// ---------------------------------------------------------------------------------------------

#[derive(Default)]
struct Warnings {
    seen: HashSet<String>,
    messages: Vec<String>,
}

impl Warnings {
    fn push(&mut self, message: String) {
        if !self.seen.contains(&message) {
            self.seen.insert(message.clone());
            self.messages.push(message);
        }
    }
}

// Repeated glTF instances often share the same accessors. Remember
// originals only on the second use and before morphs, skinning or node
// transforms. A unique mesh never pays for a second copy of its data.
#[derive(Default)]
struct Accessors<T> {
    entries: HashMap<usize, Option<Vec<T>>>,
    bytes: usize,
}

impl<T: Clone> Accessors<T> {
    // Three caches (XYZ, UV and triangle indices) live for one import.
    const MAX_BYTES: usize = 8 << 20;
    const MAX_KEYS: usize = 4096;

    fn get(&mut self, id: usize, decode: impl FnOnce() -> Result<Vec<T>, String>) -> Result<Vec<T>, String> {
        if let Some(entry) = self.entries.get_mut(&id) {
            if let Some(values) = entry {
                return Ok(values.clone());
            }
            let values = decode()?;
            let bytes = std::mem::size_of_val(values.as_slice());
            if bytes <= Self::MAX_BYTES - self.bytes {
                self.bytes += bytes;
                *entry = Some(values.clone());
            }
            return Ok(values);
        }
        let values = decode()?;
        if self.entries.len() < Self::MAX_KEYS
            && std::mem::size_of_val(values.as_slice()) <= Self::MAX_BYTES - self.bytes
        {
            self.entries.insert(id, None);
        }
        Ok(values)
    }
}

struct Doc<'a> {
    json: Value,
    buffers: Vec<Cow<'a, [u8]>>,
    base_dir: Option<PathBuf>,
    warnings: Warnings,
    /// Resolved image paths (`None`: unusable, already warned).
    images: HashMap<usize, Option<String>>,
    /// Scene nodes in traversal order (set by `primitives`).
    visited: Vec<usize>,
}

/// Validated dense storage shared by ordinary decoding and inspection.
/// An absent bufferView means a zero-initialized accessor. Sparse updates
/// are applied by the full decoder only.
struct AccessorLayout<'a> {
    count: usize,
    ct: u32,
    csize: usize,
    ncomp: usize,
    norm: bool,
    base: Option<(&'a [u8], usize)>,
    sparse: Option<&'a Value>,
}

/// The default scene's node graph: node world matrices (glTF Y-up), mesh instances (node, mesh, skin, world) and
/// the nodes in traversal order.
struct Traversal {
    worlds: Vec<Option<Mat4>>,
    instances: Vec<(usize, usize, Option<usize>, Mat4)>,
    visited: Vec<usize>,
}

/// One triangulated primitive instance in NeoBlender world space.
struct Prim {
    mesh_idx: usize,
    node_idx: usize,
    material: Option<usize>,
    texture_space: Option<Box<Mat4>>,
    positions: Vec<[f64; 3]>,
    normals: Option<Vec<[f64; 3]>>,
    uv0: Option<Vec<[f64; 2]>>,
    uv1: Option<Vec<[f64; 2]>>,
    tris: Vec<[u32; 3]>,
}

trait PrimitiveVisitor {
    fn visit(&mut self, primitive: Prim);

    /// Inspection can consume ordinary rigid triangles directly. Return
    /// the number dropped or None to request normal primitive decoding.
    fn rigid(&mut self, _doc: &Doc<'_>, _node: usize, _prim: &Value, _world: &Mat4) -> Result<Option<usize>, String> {
        Ok(None)
    }
}

impl PrimitiveVisitor for Vec<Prim> {
    fn visit(&mut self, primitive: Prim) {
        self.push(primitive);
    }
}

fn u32_at(b: &[u8], o: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(o..o.checked_add(4)?)?.try_into().ok()?))
}

fn arr<'v>(v: &'v Value, key: &str) -> &'v [Value] {
    v.get(key).and_then(Value::as_array).map_or(&[], |a| a.as_slice())
}

fn idx(v: &Value, key: &str) -> Option<usize> {
    v.get(key).and_then(Value::as_u64).map(|x| x as usize)
}

fn num(v: &Value, key: &str, default: f64) -> f64 {
    v.get(key)
        .and_then(Value::as_f64)
        .filter(|x| x.is_finite())
        .unwrap_or(default)
}

fn nums<const N: usize>(v: &Value, key: &str, default: [f64; N]) -> [f64; N] {
    match v.get(key).and_then(Value::as_array) {
        Some(a) if a.len() == N => {
            let mut out = default;
            for (o, x) in out.iter_mut().zip(a) {
                if let Some(x) = x.as_f64().filter(|x| x.is_finite()) {
                    *o = x;
                }
            }
            out
        }
        _ => default,
    }
}

fn ext<'v>(v: &'v Value, name: &str) -> Option<&'v Value> {
    v.get("extensions").and_then(|e| e.get(name))
}

/// `data:[<mime>][;base64],<payload>` (percent-encoded payloads too).
fn decode_data_uri(uri: &str) -> Result<Vec<u8>, String> {
    let rest = &uri[5..];
    let (meta, payload) = rest.split_once(',').ok_or("malformed data: URI")?;
    if meta.ends_with(";base64") {
        use base64::Engine;
        let clean: String = payload.chars().filter(|c| !c.is_ascii_whitespace()).collect();
        base64::engine::general_purpose::STANDARD
            .decode(clean.as_bytes())
            .or_else(|_| base64::engine::general_purpose::STANDARD_NO_PAD.decode(clean.as_bytes()))
            .map_err(|e| format!("invalid base64 data: URI ({e})"))
    } else {
        Ok(percent_decode(payload))
    }
}

fn percent_decode(s: &str) -> Vec<u8> {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            let hex = |c: u8| (c as char).to_digit(16);
            if let (Some(h), Some(l)) = (hex(b[i + 1]), hex(b[i + 2])) {
                out.push((h * 16 + l) as u8);
                i += 3;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    out
}

/// Peek at just the header when importing external references. MTL files
/// may mention the same large texture in multiple material slots.
pub fn checked_image_path(path: PathBuf) -> Result<PathBuf, String> {
    use std::io::Read;
    let mut header = Vec::with_capacity(16);
    std::fs::File::open(&path)
        .and_then(|file| file.take(16).read_to_end(&mut header))
        .map_err(|e| format!("cannot be read ({e})"))?;
    image_kind(&header)?;
    Ok(std::fs::canonicalize(&path).unwrap_or(path))
}

/// Image container sniffed from its first bytes: the file extension to store it under, or why it is unusable.
pub(crate) fn image_kind(head: &[u8]) -> Result<&'static str, String> {
    if head.starts_with(b"\x89PNG\r\n\x1a\n") {
        Ok("png")
    } else if head.starts_with(&[0xFF, 0xD8, 0xFF]) {
        Ok("jpg")
    } else {
        let what = if head.len() >= 12 && &head[0..4] == b"RIFF" && &head[8..12] == b"WEBP" {
            "WebP"
        } else if head.starts_with(b"\xABKTX 20\xBB") || head.starts_with(b"\xABKTX 11\xBB") {
            "KTX"
        } else if head.starts_with(b"DDS ") {
            "DDS"
        } else if head.len() >= 12 && &head[4..8] == b"ftyp" {
            "AVIF/HEIF"
        } else if head.starts_with(b"\x76\x2f\x31\x01") {
            "OpenEXR"
        } else if head.starts_with(b"#?RADIANCE") || head.starts_with(b"#?RGBE") {
            "Radiance HDR"
        } else if head.starts_with(b"BM") {
            "BMP"
        } else if head.starts_with(b"GIF8") {
            "GIF"
        } else if head.starts_with(b"II*\0") || head.starts_with(b"MM\0*") {
            "TIFF"
        } else {
            "not a recognised image"
        };
        Err(format!("is {what}; NeoBlender decodes PNG and JPEG only"))
    }
}

/// Write embedded image bytes once to `<cache>/textures/<content hash>.<ext>` (else the temp directory) and
/// return the path. Identical bytes always map to the same file, so re-imports reuse it.
pub(crate) fn store_embedded_image(bytes: &[u8], ext: &str) -> Result<String, String> {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    let name = format!("{h:016x}{:08x}-{}.{ext}", crc32fast::hash(bytes), bytes.len());
    let mut errors = Vec::new();
    for dir in [
        neoblender_ir::envvar::cache_dir().join("textures"),
        std::env::temp_dir().join("neoblender-textures"),
    ] {
        let path = dir.join(&name);
        if std::fs::metadata(&path).is_ok_and(|m| m.len() == bytes.len() as u64)
            && std::fs::read(&path).is_ok_and(|b| b == bytes)
        {
            return Ok(path.to_string_lossy().into_owned());
        }
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let tmp = dir.join(format!(
            ".{name}.{}.{}.tmp",
            std::process::id(),
            SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        let res = std::fs::create_dir_all(&dir)
            .and_then(|_| std::fs::write(&tmp, bytes))
            .and_then(|_| std::fs::rename(&tmp, &path));
        match res {
            Ok(()) => return Ok(path.to_string_lossy().into_owned()),
            Err(e) => {
                let _ = std::fs::remove_file(&tmp);
                errors.push(format!("{}: {e}", dir.display()));
            }
        }
    }
    Err(format!("could not store the embedded image ({})", errors.join("; ")))
}

/// `rel` (already percent-decoded) resolved against `base`; absolute paths, remote URLs and paths leaving `base`
/// are refused (an untrusted asset must not read arbitrary files).
pub(crate) fn resolve_relative(base: &Path, decoded: &str) -> Result<PathBuf, String> {
    if decoded.contains("://") || decoded.starts_with("file:") {
        return Err("remote / file: URIs are not read".into());
    }
    let rel = Path::new(decoded);
    let windows_abs = decoded.len() >= 2 && decoded.as_bytes()[1] == b':';
    if rel.is_absolute() || decoded.starts_with('/') || decoded.starts_with('\\') || windows_abs {
        return Err("absolute paths are not read; use a path relative to the asset".into());
    }
    let mut depth = 0i32;
    for c in rel.components() {
        match c {
            Component::ParentDir => depth -= 1,
            Component::Normal(_) => depth += 1,
            Component::CurDir => {}
            _ => return Err("invalid relative path".into()),
        }
        if depth < 0 {
            return Err("path leaves the asset's folder".into());
        }
    }
    Ok(base.join(rel))
}

impl<'a> Doc<'a> {
    fn new(json: Value, base_dir: Option<&Path>) -> Result<Self, String> {
        if !json.is_object() {
            return Err("glTF JSON is not an object".into());
        }
        let version = json
            .get("asset")
            .and_then(|a| a.get("version"))
            .and_then(Value::as_str)
            .unwrap_or("2.0");
        if !version.starts_with('2') {
            return Err(format!("glTF {version} is not supported (glTF 2.0 only)"));
        }
        Ok(Doc {
            json,
            buffers: Vec::new(),
            base_dir: base_dir.map(Path::to_path_buf),
            warnings: Warnings::default(),
            images: HashMap::new(),
            visited: Vec::new(),
        })
    }

    fn parse(bytes: &'a [u8], base_dir: Option<&Path>) -> Result<Self, String> {
        let (json, bin): (Value, Option<&'a [u8]>) = if u32_at(bytes, 0) == Some(GLB_MAGIC) {
            let version = u32_at(bytes, 4).ok_or("GLB file too short (< 12 bytes)")?;
            if version != 2 {
                return Err(format!("Unsupported GLB version: {version}"));
            }
            let declared = u32_at(bytes, 8).ok_or("GLB file too short (< 12 bytes)")? as usize;
            let end = declared.min(bytes.len());
            let (mut off, mut json, mut bin) = (12usize, None, None);
            while off + 8 <= end {
                let len = u32_at(bytes, off).unwrap_or(0) as usize;
                let kind = u32_at(bytes, off + 4).unwrap_or(0);
                let start = off + 8;
                let stop = start
                    .checked_add(len)
                    .filter(|&s| s <= end)
                    .ok_or("GLB chunk exceeds file length")?;
                match kind {
                    CHUNK_JSON if json.is_none() => json = Some(&bytes[start..stop]),
                    CHUNK_BIN if bin.is_none() => bin = Some(&bytes[start..stop]),
                    _ => {}
                }
                off = stop;
            }
            let json = json.ok_or("GLB missing JSON chunk")?;
            (
                serde_json::from_slice(json).map_err(|e| format!("Failed to parse glTF JSON chunk: {e}"))?,
                bin,
            )
        } else {
            let text = bytes.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(bytes);
            let json =
                serde_json::from_slice(text).map_err(|e| format!("not a .glb container and not glTF JSON ({e})"))?;
            (json, None)
        };
        let mut doc = Self::new(json, base_dir)?;
        let buffers = arr(&doc.json, "buffers");
        for (i, b) in buffers.iter().enumerate() {
            let len = idx(b, "byteLength").unwrap_or(0);
            let data: Cow<'a, [u8]> = match b.get("uri").and_then(Value::as_str) {
                Some(uri) if uri.starts_with("data:") => {
                    Cow::Owned(decode_data_uri(uri).map_err(|e| format!("buffer {i}: {e}"))?)
                }
                Some(uri) => {
                    let p = doc.resolve_uri(uri).map_err(|e| format!("buffer {i} ('{uri}'): {e}"))?;
                    Cow::Owned(std::fs::read(&p).map_err(|e| format!("buffer {i} ('{}'): {e}", p.display()))?)
                }
                // The GLB BIN chunk is buffer 0 without a URI.
                None if i == 0 && bin.is_some() => Cow::Borrowed(bin.unwrap_or_default()),
                // E.g. an EXT_meshopt_compression fallback buffer: only an error if a view reads it.
                None => Cow::Borrowed(&[][..]),
            };
            if data.len() < len && !(data.is_empty() && b.get("uri").is_none()) {
                return Err(format!(
                    "buffer {i} holds {} bytes, less than its byteLength {len}",
                    data.len()
                ));
            }
            doc.buffers.push(data);
        }
        Ok(doc)
    }

    /// A relative URI resolved against the asset folder; absolute paths, remote URLs and paths leaving the
    /// folder are refused (an untrusted asset must not read arbitrary files).
    fn resolve_uri(&self, uri: &str) -> Result<PathBuf, String> {
        let decoded = String::from_utf8(percent_decode(uri)).map_err(|_| "URI is not UTF-8".to_string())?;
        let base = self
            .base_dir
            .as_ref()
            .ok_or("relative URI, but the asset was read from memory (no folder)")?;
        resolve_relative(base, &decoded)
    }

    fn view(&self, bv_idx: usize) -> Result<(&[u8], Option<usize>), String> {
        let bv = arr(&self.json, "bufferViews")
            .get(bv_idx)
            .ok_or_else(|| format!("Invalid bufferView index {bv_idx}"))?;
        let buf = idx(bv, "buffer").ok_or_else(|| format!("bufferView {bv_idx} has no buffer"))?;
        let data = self
            .buffers
            .get(buf)
            .ok_or_else(|| format!("bufferView {bv_idx}: invalid buffer {buf}"))?;
        let off = idx(bv, "byteOffset").unwrap_or(0);
        let len = idx(bv, "byteLength").ok_or_else(|| format!("bufferView {bv_idx} missing byteLength"))?;
        let end = off
            .checked_add(len)
            .filter(|&e| e <= data.len())
            .ok_or_else(|| format!("bufferView {bv_idx} exceeds its buffer"))?;
        Ok((&data[off..end], idx(bv, "byteStride")))
    }

    fn accessor_layout(&self, acc_idx: usize) -> Result<AccessorLayout<'_>, String> {
        let acc = arr(&self.json, "accessors")
            .get(acc_idx)
            .ok_or_else(|| format!("Invalid accessor index {acc_idx}"))?;
        let count = idx(acc, "count").ok_or_else(|| format!("Accessor {acc_idx} missing count"))?;
        if count > MAX_ELEMENTS {
            return Err(format!(
                "Accessor {acc_idx} has {count} elements (limit {MAX_ELEMENTS})"
            ));
        }
        let ct = idx(acc, "componentType").ok_or_else(|| format!("Accessor {acc_idx} missing componentType"))? as u32;
        let csize = match ct {
            5120 | 5121 => 1,
            5122 | 5123 => 2,
            5125 | 5126 => 4,
            other => return Err(format!("Unsupported glTF componentType: {other}")),
        };
        let ncomp = match acc.get("type").and_then(Value::as_str).unwrap_or("") {
            "SCALAR" => 1,
            "VEC2" => 2,
            "VEC3" => 3,
            "VEC4" | "MAT2" => 4,
            "MAT3" => 9,
            "MAT4" => 16,
            other => return Err(format!("Unsupported glTF accessor type: {other}")),
        };
        let norm = acc.get("normalized").and_then(Value::as_bool).unwrap_or(false);
        let elem = csize * ncomp;
        let base = if let Some(bv) = idx(acc, "bufferView") {
            let (data, stride) = self.view(bv)?;
            let stride = stride.unwrap_or(elem).max(elem);
            let off = idx(acc, "byteOffset").unwrap_or(0);
            let rows = if count == 0 {
                &data[..0]
            } else {
                let end = (count - 1)
                    .checked_mul(stride)
                    .and_then(|x| x.checked_add(off))
                    .and_then(|x| x.checked_add(elem))
                    .filter(|&x| x <= data.len())
                    .ok_or_else(|| format!("Accessor {acc_idx} exceeds its bufferView"))?;
                &data[off..end]
            };
            Some((rows, stride))
        } else {
            None
        };
        Ok(AccessorLayout {
            count,
            ct,
            csize,
            ncomp,
            norm,
            base,
            sparse: acc.get("sparse"),
        })
    }

    /// An accessor as flat f64 components (normalized integers mapped to [0,1] / [-1,1]; sparse substitution
    /// applied), plus its component count per element.
    fn accessor(&self, acc_idx: usize) -> Result<(Vec<f64>, usize), String> {
        let AccessorLayout {
            count,
            ct,
            csize,
            ncomp,
            norm,
            base,
            sparse,
        } = self.accessor_layout(acc_idx)?;
        let elem = csize * ncomp;
        let mut out = vec![0.0f64; count * ncomp];
        let read = |d: &[u8], o: usize| -> f64 {
            match ct {
                5120 => {
                    let v = d[o] as i8 as f64;
                    if norm {
                        (v / 127.0).max(-1.0)
                    } else {
                        v
                    }
                }
                5121 => {
                    let v = d[o] as f64;
                    if norm {
                        v / 255.0
                    } else {
                        v
                    }
                }
                5122 => {
                    let v = i16::from_le_bytes([d[o], d[o + 1]]) as f64;
                    if norm {
                        (v / 32767.0).max(-1.0)
                    } else {
                        v
                    }
                }
                5123 => {
                    let v = u16::from_le_bytes([d[o], d[o + 1]]) as f64;
                    if norm {
                        v / 65535.0
                    } else {
                        v
                    }
                }
                5125 => u32::from_le_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]]) as f64,
                _ => f32::from_le_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]]) as f64,
            }
        };
        if let Some((data, stride)) = base {
            for i in 0..count {
                let o = i * stride;
                for c in 0..ncomp {
                    out[i * ncomp + c] = read(data, o + c * csize);
                }
            }
        }
        if let Some(sp) = sparse {
            let n = idx(sp, "count").unwrap_or(0);
            if n > count {
                return Err(format!("Accessor {acc_idx}: sparse count exceeds count"));
            }
            let si = sp.get("indices").ok_or("sparse accessor without indices")?;
            let sv = sp.get("values").ok_or("sparse accessor without values")?;
            let ict = idx(si, "componentType").unwrap_or(5125) as u32;
            let isz = match ict {
                5121 => 1,
                5123 => 2,
                5125 => 4,
                _ => return Err(format!("Accessor {acc_idx}: invalid sparse index type")),
            };
            let (id, _) = self.view(idx(si, "bufferView").ok_or("sparse indices without bufferView")?)?;
            let (vd, _) = self.view(idx(sv, "bufferView").ok_or("sparse values without bufferView")?)?;
            let io = idx(si, "byteOffset").unwrap_or(0);
            let vo = idx(sv, "byteOffset").unwrap_or(0);
            let need_i = n.checked_mul(isz).and_then(|x| x.checked_add(io));
            let need_v = n.checked_mul(elem).and_then(|x| x.checked_add(vo));
            if need_i.is_none_or(|x| x > id.len()) || need_v.is_none_or(|x| x > vd.len()) {
                return Err(format!("Accessor {acc_idx}: sparse data exceeds its bufferView"));
            }
            for k in 0..n {
                let o = io + k * isz;
                let target = match isz {
                    1 => id[o] as usize,
                    2 => u16::from_le_bytes([id[o], id[o + 1]]) as usize,
                    _ => u32::from_le_bytes([id[o], id[o + 1], id[o + 2], id[o + 3]]) as usize,
                };
                if target >= count {
                    return Err(format!("Accessor {acc_idx}: sparse index out of range"));
                }
                for c in 0..ncomp {
                    out[target * ncomp + c] = read(vd, vo + k * elem + c * csize);
                }
            }
        }
        Ok((out, ncomp))
    }

    fn vec3s(&self, acc: usize) -> Result<Vec<[f64; 3]>, String> {
        let (v, n) = self.accessor(acc)?;
        if n < 3 {
            return Err(format!("Accessor {acc} is not VEC3"));
        }
        Ok(v.chunks_exact(n).map(|c| [c[0], c[1], c[2]]).collect())
    }

    fn vec2s(&self, acc: usize) -> Result<Vec<[f64; 2]>, String> {
        let (v, n) = self.accessor(acc)?;
        if n < 2 {
            return Err(format!("Accessor {acc} is not VEC2"));
        }
        Ok(v.chunks_exact(n).map(|c| [c[0], c[1]]).collect())
    }

    fn vec4s(&self, acc: usize) -> Result<Vec<[f64; 4]>, String> {
        let (v, n) = self.accessor(acc)?;
        if n < 4 {
            return Err(format!("Accessor {acc} is not VEC4"));
        }
        Ok(v.chunks_exact(n).map(|c| [c[0], c[1], c[2], c[3]]).collect())
    }

    // -----------------------------------------------------------------------------------------
    // Extensions
    // -----------------------------------------------------------------------------------------

    fn check_extensions(&mut self) -> Result<(), String> {
        let list = |k: &str| -> Vec<String> {
            arr(&self.json, k)
                .iter()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect()
        };
        let required = list("extensionsRequired");
        let mut used = list("extensionsUsed");
        for r in &required {
            if !used.contains(r) {
                used.push(r.clone());
            }
        }
        let image_ext = |e: &str| IMAGE_EXTENSIONS.iter().any(|(n, _)| *n == e);
        let unsupported: Vec<String> = required
            .iter()
            .filter(|e| !SUPPORTED_EXTENSIONS.contains(&e.as_str()) && !image_ext(e))
            .map(|e| match e.as_str() {
                "KHR_draco_mesh_compression" => format!("{e} (Draco-compressed geometry)"),
                "EXT_meshopt_compression" | "KHR_meshopt_compression" => format!("{e} (meshopt-compressed buffers)"),
                "EXT_mesh_gpu_instancing" => format!("{e} (GPU instances)"),
                _ => e.clone(),
            })
            .collect();
        if !unsupported.is_empty() {
            let compressed = unsupported.iter().any(|e| e.contains("compress"));
            return Err(format!(
                "glTF requires extension(s) NeoBlender cannot import: {}{}",
                unsupported.join(", "),
                if compressed {
                    ". Re-export the asset without mesh compression (e.g. import it in Blender and export glTF with compression off)"
                } else {
                    ""
                }
            ));
        }
        for e in used {
            if SUPPORTED_EXTENSIONS.contains(&e.as_str()) || image_ext(&e) {
                continue; // image formats are reported per texture
            }
            let why = match e.as_str() {
                "KHR_lights_punctual" => "the file's lights are not imported (add light_* to the scene)".to_string(),
                "KHR_materials_variants" => "material variants are not imported (default materials used)".into(),
                "KHR_draco_mesh_compression" | "EXT_meshopt_compression" | "KHR_meshopt_compression" => {
                    "compressed data ignored; the uncompressed fallback geometry is used".into()
                }
                "EXT_mesh_gpu_instancing" => "GPU instances are not imported (only the nodes themselves)".into(),
                "KHR_materials_pbrSpecularGlossiness" => {
                    "specular-glossiness materials are not converted (the metallic-roughness fallback is used)".into()
                }
                "KHR_animation_pointer" => "animations are not imported".into(),
                x if x.starts_with("KHR_materials_") => "no NeoBlender material equivalent; ignored".into(),
                _ => "unknown extension; ignored".into(),
            };
            self.warnings.push(format!("glTF extension {e}: {why}"));
        }
        Ok(())
    }

    // -----------------------------------------------------------------------------------------
    // Geometry
    // -----------------------------------------------------------------------------------------

    fn traverse(&self) -> Traversal {
        let nodes = arr(&self.json, "nodes");
        let roots: Vec<usize> = if let Some(scenes) = self.json.get("scenes").and_then(Value::as_array) {
            let si = idx(&self.json, "scene").unwrap_or(0);
            scenes
                .get(si)
                .or_else(|| scenes.first())
                .map(|s| {
                    arr(s, "nodes")
                        .iter()
                        .filter_map(|x| x.as_u64().map(|u| u as usize))
                        .collect()
                })
                .unwrap_or_default()
        } else {
            let children: HashSet<usize> = nodes
                .iter()
                .flat_map(|n| arr(n, "children").iter().filter_map(|x| x.as_u64().map(|u| u as usize)))
                .collect();
            (0..nodes.len()).filter(|i| !children.contains(i)).collect()
        };
        // Node world matrices (glTF Y-up) and mesh instances in traversal order.
        let mut worlds: Vec<Option<Mat4>> = vec![None; nodes.len()];
        let mut instances: Vec<(usize, usize, Option<usize>, Mat4)> = Vec::new();
        let mut visited = Vec::new();
        let mut stack: Vec<_> = roots.iter().rev().map(|&r| (r, Mat4::IDENTITY)).collect();
        let mut visits = 0usize;
        while let Some((ni, parent)) = stack.pop() {
            visits += 1;
            // Iterative traversal. Every node can expand at most once, so a
            // valid deep chain needs no cut-off. Also bound malformed fan-in.
            if visits > nodes.len().saturating_mul(4).saturating_add(16) {
                break;
            }
            if ni >= nodes.len() || worlds[ni].is_some() {
                continue;
            }
            let node = &nodes[ni];
            let world = parent.mul(&node_local_mat4(node));
            worlds[ni] = Some(world);
            visited.push(ni);
            if let Some(mi) = idx(node, "mesh") {
                instances.push((ni, mi, idx(node, "skin"), world));
            }
            for c in arr(node, "children").iter().rev().filter_map(|x| x.as_u64()) {
                if let Ok(child) = usize::try_from(c) {
                    stack.push((child, world));
                }
            }
        }
        Traversal {
            worlds,
            instances,
            visited,
        }
    }

    fn primitives(&mut self) -> Result<Vec<Prim>, String> {
        let mut out = Vec::new();
        self.visit_primitives(self.traverse(), &mut out)?;
        Ok(out)
    }

    /// Importers retain the decoded primitives. Export inspection can
    /// measure and release each primitive before decoding the next.
    fn visit_primitives(&mut self, traversal: Traversal, visitor: &mut impl PrimitiveVisitor) -> Result<(), String> {
        let nodes = arr(&self.json, "nodes");
        let meshes = arr(&self.json, "meshes");
        if nodes.is_empty() {
            return Ok(());
        }
        let Traversal {
            worlds,
            instances,
            visited,
        } = traversal;
        self.visited = visited;
        if meshes.is_empty() {
            return Ok(());
        }
        let skins = arr(&self.json, "skins");
        let materials = arr(&self.json, "materials");
        let mut xyz = Accessors::default();
        let mut uv = Accessors::default();
        let mut indices = Accessors::default();
        let n_anim = arr(&self.json, "animations").len();
        if n_anim > 0 {
            self.warnings.push(format!(
                "{n_anim} animation(s) not imported (geometry is in the file's static pose)"
            ));
        }
        let n_cam = arr(&self.json, "cameras").len();
        if n_cam > 0 {
            self.warnings.push(format!("{n_cam} camera(s) not imported"));
        }
        let (mut skipped_lines, mut bad_tris) = (0usize, 0usize);
        for (ni, mi, skin, world) in instances {
            let mesh = meshes.get(mi).ok_or_else(|| format!("Invalid mesh index {mi}"))?;
            let mesh_name = mesh.get("name").and_then(Value::as_str).unwrap_or("");
            let skin_mats: Option<Vec<Mat4>> = match skin.and_then(|s| skins.get(s)) {
                Some(sk) => {
                    let joints: Vec<usize> = arr(sk, "joints")
                        .iter()
                        .filter_map(|x| x.as_u64().map(|u| u as usize))
                        .collect();
                    let ibms: Vec<Mat4> = match idx(sk, "inverseBindMatrices") {
                        Some(a) => {
                            let (v, n) = self.accessor(a)?;
                            if n != 16 {
                                return Err(format!("Accessor {a} is not MAT4"));
                            }
                            v.chunks_exact(16)
                                .map(|c| {
                                    let mut cols = [[0.0; 4]; 4];
                                    for (k, x) in c.iter().enumerate() {
                                        cols[k / 4][k % 4] = *x;
                                    }
                                    Mat4 { cols }
                                })
                                .collect()
                        }
                        None => vec![Mat4::IDENTITY; joints.len()],
                    };
                    let label = sk.get("name").and_then(Value::as_str).unwrap_or(mesh_name);
                    self.warnings.push(format!(
                        "skinned mesh '{label}' imported in its current pose; the skin and its animation are not imported"
                    ));
                    Some(
                        joints
                            .iter()
                            .enumerate()
                            .map(|(k, &j)| {
                                let jw = worlds.get(j).copied().flatten().unwrap_or(Mat4::IDENTITY);
                                jw.mul(ibms.get(k).unwrap_or(&Mat4::IDENTITY))
                            })
                            .collect(),
                    )
                }
                None => None,
            };
            let weights_default: Vec<f64> = {
                let node_w = arr(&nodes[ni], "weights");
                let w = if node_w.is_empty() {
                    arr(mesh, "weights")
                } else {
                    node_w
                };
                w.iter().map(|x| x.as_f64().unwrap_or(0.0)).collect()
            };
            for prim in arr(mesh, "primitives") {
                let mode = idx(prim, "mode").unwrap_or(4);
                if !(4..=6).contains(&mode) {
                    skipped_lines += 1;
                    continue;
                }
                let Some(attrs) = prim.get("attributes") else { continue };
                let Some(pos_acc) = idx(attrs, "POSITION") else {
                    if ext(prim, "KHR_draco_mesh_compression").is_some() {
                        self.warnings.push(format!(
                            "mesh '{mesh_name}': a Draco-compressed primitive has no fallback geometry and was skipped"
                        ));
                    }
                    continue;
                };
                if mode == 4 && skin.is_none() && arr(prim, "targets").is_empty() {
                    if let Some(dropped) = visitor.rigid(self, ni, prim, &world)? {
                        bad_tris += dropped;
                        continue;
                    }
                }
                let mut pos = xyz.get(pos_acc, || self.vec3s(pos_acc))?;
                if pos.is_empty() {
                    continue;
                }
                let n_verts = pos.len();
                let mut nrm = match idx(attrs, "NORMAL") {
                    Some(a) => Some(xyz.get(a, || self.vec3s(a))?).filter(|v| v.len() == n_verts),
                    None => None,
                };
                let uv0 = match idx(attrs, "TEXCOORD_0") {
                    Some(a) => Some(uv.get(a, || self.vec2s(a))?).filter(|v| v.len() == n_verts),
                    None => None,
                };
                let uv1 = match idx(attrs, "TEXCOORD_1") {
                    Some(a) => Some(uv.get(a, || self.vec2s(a))?).filter(|v| v.len() == n_verts),
                    None => None,
                };
                if attrs.get("COLOR_0").is_some() {
                    self.warnings.push(format!(
                        "mesh '{mesh_name}': vertex colors (COLOR_0) are not imported (NeoBlender materials have no per-vertex color)"
                    ));
                }
                // Morph targets at their default weights.
                for (t, target) in arr(prim, "targets").iter().enumerate() {
                    let w = weights_default.get(t).copied().unwrap_or(0.0);
                    if w == 0.0 || !w.is_finite() {
                        continue;
                    }
                    if let Some(a) = idx(target, "POSITION") {
                        for (p, d) in pos.iter_mut().zip(xyz.get(a, || self.vec3s(a))?) {
                            for k in 0..3 {
                                p[k] += w * d[k];
                            }
                        }
                    }
                    if let (Some(a), Some(ns)) = (idx(target, "NORMAL"), nrm.as_mut()) {
                        for (n, d) in ns.iter_mut().zip(xyz.get(a, || self.vec3s(a))?) {
                            for k in 0..3 {
                                n[k] += w * d[k];
                            }
                        }
                    }
                }
                let flat: Vec<u32> = match idx(prim, "indices") {
                    Some(a) => indices.get(a, || Ok(self.accessor(a)?.0.into_iter().map(|x| x as u32).collect()))?,
                    None => (0..n_verts as u32).collect(),
                };
                let mut tris: Vec<[u32; 3]> = Vec::with_capacity(flat.len() / 3);
                match mode {
                    4 => tris.extend(flat.chunks_exact(3).map(|c| [c[0], c[1], c[2]])),
                    5 => {
                        for i in 0..flat.len().saturating_sub(2) {
                            tris.push(if i % 2 == 0 {
                                [flat[i], flat[i + 1], flat[i + 2]]
                            } else {
                                [flat[i], flat[i + 2], flat[i + 1]]
                            });
                        }
                    }
                    _ => {
                        for i in 1..flat.len().saturating_sub(1) {
                            tris.push([flat[0], flat[i], flat[i + 1]]);
                        }
                    }
                }
                let before = tris.len();
                tris.retain(|t| t.iter().all(|&i| (i as usize) < n_verts));
                bad_tris += before - tris.len();
                // Positions / normals to NeoBlender world space (skin pose or node matrix).
                let joints = match (&skin_mats, idx(attrs, "JOINTS_0"), idx(attrs, "WEIGHTS_0")) {
                    (Some(_), Some(j), Some(w)) => {
                        let (j, w) = (self.vec4s(j)?, self.vec4s(w)?);
                        (j.len() == n_verts && w.len() == n_verts).then_some((j, w))
                    }
                    _ => None,
                };
                let mut flip = mat4_det3(&world) < 0.0;
                let mut neg = 0usize;
                // `world.transform_normal` per vertex, with the inverse-transpose computed once (same result).
                let world_normal = world.inverse().map(|inv| inv.transpose());
                for i in 0..n_verts {
                    let m = match (&joints, &skin_mats) {
                        (Some((j, w)), Some(mats)) => {
                            let mut m = Mat4 { cols: [[0.0; 4]; 4] };
                            let mut sum = 0.0;
                            for k in 0..4 {
                                let wk = w[i][k];
                                if wk.abs() > 1e-12 {
                                    if let Some(jm) = mats.get(j[i][k] as usize) {
                                        for c in 0..4 {
                                            for r in 0..4 {
                                                m.cols[c][r] += jm.cols[c][r] * wk;
                                            }
                                        }
                                        sum += wk;
                                    }
                                }
                            }
                            if sum.abs() < 1e-9 {
                                world
                            } else {
                                m
                            }
                        }
                        _ => world,
                    };
                    if joints.is_some() && mat4_det3(&m) < 0.0 {
                        neg += 1;
                    }
                    pos[i] = y_to_z(m.transform_point(Vec3::from_array(pos[i])).to_array());
                    if let Some(ns) = &mut nrm {
                        let n = Vec3::from_array(ns[i]);
                        let n = match (&joints, &world_normal) {
                            (Some(_), _) => m.transform_normal(n),
                            (None, Some(t)) => t.transform_vector(n).normalized(),
                            (None, None) => world.transform_vector(n).normalized(),
                        };
                        ns[i] = y_to_z(n.to_array());
                    }
                }
                if joints.is_some() {
                    flip = neg * 2 > n_verts;
                }
                if flip {
                    for t in &mut tris {
                        t.swap(1, 2);
                    }
                }
                // Triangles touching non-finite positions would break the BVH.
                let before = tris.len();
                tris.retain(|t| t.iter().all(|&i| pos[i as usize].iter().all(|x| x.is_finite())));
                bad_tris += before - tris.len();
                if tris.is_empty() {
                    continue;
                }
                let texture_space = idx(prim, "material")
                    .and_then(|i| materials.get(i))
                    .and_then(|material| {
                        procedural::texture_space(material, mesh, world_normal.map(|m| m.transpose()))
                    });
                visitor.visit(Prim {
                    texture_space,
                    mesh_idx: mi,
                    node_idx: ni,
                    material: idx(prim, "material"),
                    positions: pos,
                    normals: nrm,
                    uv0,
                    uv1,
                    tris,
                });
            }
        }
        if skipped_lines > 0 {
            self.warnings
                .push(format!("{skipped_lines} point / line primitive(s) skipped"));
        }
        if bad_tris > 0 {
            self.warnings.push(format!(
                "{bad_tris} triangle(s) with out-of-range indices or non-finite positions dropped"
            ));
        }
        Ok(())
    }

    /// See [`GltfFacts`].
    fn facts(&self) -> Result<GltfFacts, String> {
        let nodes = arr(&self.json, "nodes");
        let meshes = arr(&self.json, "meshes");
        let accessors = arr(&self.json, "accessors");
        let materials = arr(&self.json, "materials");
        let count = |a: Option<usize>| {
            a.and_then(|a| accessors.get(a))
                .and_then(|a| idx(a, "count"))
                .unwrap_or(0)
        };
        let mut out = GltfFacts::default();
        let (mut used_materials, mut used_skins) = (Vec::new(), Vec::new());
        for (ni, mi, skin, _) in self.traverse().instances {
            let Some(mesh) = meshes.get(mi) else { continue };
            if let Some(s) = skin.filter(|s| !used_skins.contains(s)) {
                used_skins.push(s);
            }
            let mut primitives = Vec::new();
            for prim in arr(mesh, "primitives") {
                let attrs = prim.get("attributes");
                let vertices = count(attrs.and_then(|a| idx(a, "POSITION")));
                let n = idx(prim, "indices").map_or(vertices, |a| count(Some(a)));
                let triangles = match idx(prim, "mode").unwrap_or(4) {
                    4 => n / 3,
                    5 | 6 => n.saturating_sub(2),
                    _ => 0,
                };
                let sets = (0..8)
                    .take_while(|k| attrs.and_then(|a| a.get(format!("JOINTS_{k}"))).is_some())
                    .count();
                let material = idx(prim, "material");
                if let Some(m) = material.filter(|m| !used_materials.contains(m)) {
                    used_materials.push(m);
                }
                let m = material.and_then(|m| materials.get(m));
                primitives.push(GltfPrimitive {
                    vertices,
                    triangles,
                    influences: 4 * sets,
                    morph_targets: arr(prim, "targets").len(),
                    blend: m.and_then(|m| m.get("alphaMode")).and_then(Value::as_str) == Some("BLEND"),
                    double_sided: m
                        .and_then(|m| m.get("doubleSided"))
                        .and_then(Value::as_bool)
                        .unwrap_or(false),
                });
            }
            out.instances.push(GltfInstance {
                node: nodes
                    .get(ni)
                    .and_then(|n| n.get("name"))
                    .and_then(Value::as_str)
                    .map_or_else(|| format!("node{ni}"), str::to_string),
                primitives,
            });
        }
        let skins = arr(&self.json, "skins");
        out.skin_joints = used_skins
            .iter()
            .filter_map(|&s| skins.get(s))
            .map(|s| arr(s, "joints").len())
            .collect();
        // Images by the slots that sample them (an image-format extension's source when there is no PNG / JPEG).
        let textures = arr(&self.json, "textures");
        let images = arr(&self.json, "images");
        let mut seen: HashMap<usize, usize> = HashMap::new();
        for m in used_materials.iter().filter_map(|&m| materials.get(m)) {
            let mut infos: Vec<(&str, &Value)> = Vec::new();
            if let Some(pbr) = m.get("pbrMetallicRoughness") {
                for k in ["baseColorTexture", "metallicRoughnessTexture"] {
                    infos.extend(pbr.get(k).map(|v| (k, v)));
                }
            }
            for k in ["normalTexture", "occlusionTexture", "emissiveTexture"] {
                infos.extend(m.get(k).map(|v| (k, v)));
            }
            for e in m
                .get("extensions")
                .and_then(Value::as_object)
                .into_iter()
                .flat_map(|e| e.values())
            {
                for (k, v) in e.as_object().into_iter().flatten() {
                    if k.ends_with("Texture") && v.get("index").is_some() {
                        infos.push((k.as_str(), v));
                    }
                }
            }
            for (slot, info) in infos {
                let Some(tex) = idx(info, "index").and_then(|t| textures.get(t)) else {
                    continue;
                };
                let source = idx(tex, "source").or_else(|| {
                    tex.get("extensions")
                        .and_then(Value::as_object)
                        .and_then(|e| e.values().find_map(|x| idx(x, "source")))
                });
                let Some(ii) = source else { continue };
                if let Some(&k) = seen.get(&ii) {
                    if !out.images[k].slots.iter().any(|s| s == slot) {
                        out.images[k].slots.push(slot.to_string());
                    }
                    continue;
                }
                let img = images.get(ii).unwrap_or(&Value::Null);
                let uri = img.get("uri").and_then(Value::as_str);
                let size = if let Some(bv) = idx(img, "bufferView") {
                    self.view(bv).ok().and_then(|(b, _)| image_size(b))
                } else if let Some(u) = uri.filter(|u| u.starts_with("data:")) {
                    decode_data_uri(u).ok().and_then(|b| image_size(&b))
                } else if let Some(u) = uri {
                    self.resolve_uri(u)
                        .ok()
                        .and_then(|p| std::fs::read(p).ok())
                        .and_then(|b| image_size(&b))
                } else {
                    None
                };
                let name = img
                    .get("name")
                    .and_then(Value::as_str)
                    .or_else(|| uri.filter(|u| !u.starts_with("data:")))
                    .map_or_else(|| format!("image{ii}"), str::to_string);
                seen.insert(ii, out.images.len());
                out.images.push(GltfImage {
                    name,
                    size,
                    slots: vec![slot.to_string()],
                });
            }
        }
        Ok(out)
    }

    // -----------------------------------------------------------------------------------------
    // Asset: parts + materials
    // -----------------------------------------------------------------------------------------

    /// Move arrays out after geometry decoding, retaining images and
    /// samplers in the document for texture conversion.
    fn take_array(&mut self, key: &str) -> Vec<Value> {
        self.json
            .get_mut(key)
            .and_then(Value::as_array_mut)
            .map(std::mem::take)
            .unwrap_or_default()
    }

    fn build_asset(mut self, prims: Vec<Prim>) -> Result<ImportedAsset, String> {
        let nodes = self.take_array("nodes");
        let meshes = self.take_array("meshes");
        let mut materials = MaterialTable::new(self.take_array("materials"));
        // Distinct materials per mesh (to decide whether part names carry the material).
        let mut mesh_mats: HashMap<usize, HashSet<Option<usize>>> = HashMap::new();
        for p in &prims {
            mesh_mats.entry(p.mesh_idx).or_default().insert(p.material);
        }
        let mut asset = ImportedAsset::default();
        let mut part_of = HashMap::<(usize, Option<usize>, Option<usize>), usize>::new();
        let mut part_names = HashMap::new();
        // Further instances of a part's (mesh, material), merged once at the end.
        let mut more: HashMap<usize, Vec<ImportedPart>> = HashMap::new();
        let mut part_tris: Vec<usize> = Vec::new();
        let mut node_tris: HashMap<usize, Vec<(usize, std::ops::Range<usize>)>> = HashMap::new();
        for p in prims {
            let mat = materials.resolve(&mut self, p.material);
            let mut mesh = prim_mesh(p.positions, p.normals, p.uv0, p.uv1, p.tris);
            // Distinct node transforms imply distinct procedural coordinates.
            // Ordinary repeated instances can still share one imported part.
            let mut frame_id = None;
            if let Some(m) = mat.map(|i| &materials.values[i]) {
                if !matches!(m.procedural, neoblender_ir::ProceduralTex::None)
                    || (m.anisotropic > 0.0 && p.texture_space.is_some())
                {
                    if let Some(space) = p.texture_space {
                        mesh.texture_spaces.push(Some(*space));
                        frame_id = Some(p.node_idx);
                    } else {
                        self.warnings.push(format!(
                            "material '{}': invalid procedural coordinates, using mesh coordinates",
                            m.name
                        ));
                    }
                }
            }
            let key = (p.mesh_idx, p.material, frame_id);
            let n_tris = mesh.indices.len();
            let part = match part_of.get(&key) {
                Some(&i) => {
                    more.entry(i).or_default().push(ImportedPart {
                        name: String::new(),
                        mesh,
                        material: mat,
                    });
                    i
                }
                None => {
                    let mesh_json = &meshes[p.mesh_idx];
                    let base = mesh_json
                        .get("name")
                        .and_then(Value::as_str)
                        .or_else(|| {
                            nodes
                                .get(p.node_idx)
                                .and_then(|n| n.get("name"))
                                .and_then(Value::as_str)
                        })
                        .filter(|s| !s.trim().is_empty())
                        .map(str::to_string)
                        .unwrap_or_else(|| format!("mesh{}", p.mesh_idx));
                    let several = mesh_mats.get(&p.mesh_idx).is_some_and(|s| s.len() > 1);
                    let name = match (several, p.material.and_then(|m| materials.names.get(m))) {
                        (true, Some(mn)) => format!("{base}_{mn}"),
                        (true, None) => format!("{base}_default"),
                        _ => base,
                    };
                    part_of.insert(key, asset.parts.len());
                    asset.parts.push(ImportedPart {
                        name: unique(name, &mut part_names),
                        mesh,
                        material: mat,
                    });
                    part_tris.push(0);
                    asset.parts.len() - 1
                }
            };
            let start = part_tris[part];
            part_tris[part] += n_tris;
            node_tris
                .entry(p.node_idx)
                .or_default()
                .push((part, start..start + n_tris));
        }
        for (i, rest) in more {
            let first = std::mem::replace(&mut asset.parts[i].mesh, TriMesh::default());
            let mut parts = vec![ImportedPart {
                name: String::new(),
                mesh: first,
                material: None,
            }];
            parts.extend(rest);
            asset.parts[i].mesh = ImportedAsset {
                parts,
                ..Default::default()
            }
            .merged()
            .0;
        }
        asset.nodes = self
            .visited
            .iter()
            .map(|&ni| ImportedNode {
                name: nodes
                    .get(ni)
                    .and_then(|n| n.get("name"))
                    .and_then(Value::as_str)
                    .map_or_else(|| format!("node{ni}"), str::to_string),
                tris: node_tris.remove(&ni).unwrap_or_default(),
            })
            .collect();
        asset.materials = materials.values;
        asset.warnings = self.warnings.messages;
        Ok(asset)
    }

    // -----------------------------------------------------------------------------------------
    // Materials and textures
    // -----------------------------------------------------------------------------------------

    fn convert_material(&mut self, m: &Value, name: &str) -> Material {
        let mut mat = Material::preset("studio_clay");
        mat.name = name.to_string();
        let empty = Value::Null;
        let pbr = m.get("pbrMetallicRoughness").unwrap_or(&empty);
        let bcf = nums(pbr, "baseColorFactor", [1.0, 1.0, 1.0, 1.0]);
        mat.base_color = [bcf[0] as f32, bcf[1] as f32, bcf[2] as f32];
        let factor_alpha = bcf[3].clamp(0.0, 1.0) as f32;
        mat.metallic = num(pbr, "metallicFactor", 1.0).clamp(0.0, 1.0) as f32;
        mat.roughness = num(pbr, "roughnessFactor", 1.0).clamp(0.0, 1.0) as f32;
        mat.ior = 1.5; // glTF default (KHR_materials_ior)
        mat.clearcoat = 0.0;
        mat.clearcoat_roughness = 0.0;
        let ef = nums(m, "emissiveFactor", [0.0, 0.0, 0.0]);
        mat.emission = [ef[0] as f32, ef[1] as f32, ef[2] as f32];
        let strength = ext(m, "KHR_materials_emissive_strength").map_or(1.0, |e| num(e, "emissiveStrength", 1.0));
        mat.emission_strength = if mat.emission.iter().any(|&c| c > 0.0) {
            strength.max(0.0) as f32
        } else {
            0.0
        };

        let mut maps = MaterialMaps {
            ao_indirect_only: true,
            ..MaterialMaps::default()
        };
        maps.base_color = self.texture(name, "baseColorTexture", pbr.get("baseColorTexture"), true);
        let mr = self.texture(
            name,
            "metallicRoughnessTexture",
            pbr.get("metallicRoughnessTexture"),
            false,
        );
        maps.roughness = mr.clone();
        maps.metallic = mr;
        if let Some(info) = m.get("normalTexture") {
            maps.normal = self.texture(name, "normalTexture", Some(info), false);
            // glTF normal maps are +Y up in image space; NeoBlender's tangent frame follows +v (image down for
            // glTF UVs), so the green axis is negated (as three.js does for glTF without tangents).
            let s = num(info, "scale", 1.0) as f32;
            maps.normal_scale = [s, -s];
        }
        if let Some(info) = m.get("occlusionTexture") {
            maps.ao = self.texture(name, "occlusionTexture", Some(info), false);
            maps.ao_strength = num(info, "strength", 1.0).clamp(0.0, 1.0) as f32;
        }
        maps.emissive = self.texture(name, "emissiveTexture", m.get("emissiveTexture"), true);
        if maps.emissive.is_some() && mat.emission_strength == 0.0 && mat.emission.iter().all(|&c| c == 0.0) {
            // emissiveFactor defaults to black: the texture alone emits nothing (spec), keep it for export only.
            mat.emission_strength = 0.0;
        }

        match m.get("alphaMode").and_then(Value::as_str).unwrap_or("OPAQUE") {
            "MASK" => {
                let cutoff = num(m, "alphaCutoff", 0.5).clamp(0.0, 1.0) as f32;
                if maps.base_color.is_some() {
                    mat.alpha = factor_alpha;
                    maps.alpha_test = cutoff.max(1e-6);
                } else {
                    mat.alpha = if factor_alpha >= cutoff { 1.0 } else { 0.0 };
                }
            }
            "BLEND" => {
                mat.alpha = factor_alpha;
                maps.transparent = maps.base_color.is_some();
            }
            _ => mat.alpha = 1.0,
        }

        let mut unmapped: Vec<String> = Vec::new();
        if let Some(e) = ext(m, "KHR_materials_unlit") {
            let _ = e;
            maps.unlit = true;
            mat.emission = mat.base_color;
            mat.emission_strength = 1.0;
        }
        if let Some(e) = ext(m, "KHR_materials_transmission") {
            mat.transmission = num(e, "transmissionFactor", 0.0).clamp(0.0, 1.0) as f32;
            if e.get("transmissionTexture").is_some() {
                unmapped.push("transmissionTexture".into());
            }
        }
        if let Some(e) = ext(m, "KHR_materials_ior") {
            let ior = num(e, "ior", 1.5);
            // ior = 0 is the spec's "perfectly reflective" special case; clamp to the renderer's range.
            mat.ior = if ior >= 1.0 { ior as f32 } else { 1.5 };
            if ior < 1.0 {
                unmapped.push(format!("ior {ior}"));
            }
        }
        if let Some(e) = ext(m, "KHR_materials_volume") {
            if mat.transmission > 0.0 {
                mat.thickness = Some(num(e, "thicknessFactor", 0.0).max(0.0) as f32);
                let d = num(e, "attenuationDistance", f64::INFINITY);
                if d.is_finite() && d > 0.0 {
                    mat.attenuation_distance = Some(d as f32);
                }
                if mat.attenuation_distance.is_some() || e.get("attenuationColor").is_some() {
                    let c = nums(e, "attenuationColor", [1.0, 1.0, 1.0]);
                    mat.attenuation_color = Some([c[0] as f32, c[1] as f32, c[2] as f32]);
                }
            }
            if e.get("thicknessTexture").is_some() {
                unmapped.push("thicknessTexture".into());
            }
        } else if mat.transmission > 0.0 {
            // Without KHR_materials_volume a glTF transmissive surface is thin-walled (three.js semantics).
            mat.thickness = Some(0.0);
        }
        if let Some(e) = ext(m, "KHR_materials_clearcoat") {
            mat.clearcoat = num(e, "clearcoatFactor", 0.0).clamp(0.0, 1.0) as f32;
            mat.clearcoat_roughness = num(e, "clearcoatRoughnessFactor", 0.0).clamp(0.0, 1.0) as f32;
            for t in [
                "clearcoatTexture",
                "clearcoatRoughnessTexture",
                "clearcoatNormalTexture",
            ] {
                if e.get(t).is_some() {
                    unmapped.push(t.into());
                }
            }
        }
        if let Some(e) = ext(m, "KHR_materials_anisotropy") {
            mat.anisotropic = num(e, "anisotropyStrength", 0.).clamp(0., 1.) as f32;
            if e.get("anisotropyTexture").is_some() {
                unmapped.push("anisotropyTexture".into());
            }
            if num(e, "anisotropyRotation", 0.).abs() > 1e-6 {
                unmapped.push("anisotropyRotation".into());
            }
        }
        if procedural::restore(m, &mut mat).is_err() {
            unmapped.push("invalid or unsupported NeoBlender procedural recipe".into());
        }
        if let Some(e) = ext(m, "KHR_materials_specular") {
            let f = num(e, "specularFactor", 1.0).clamp(0.0, 1.0);
            let c = nums(e, "specularColorFactor", [1.0, 1.0, 1.0]);
            let cmax = c[0].max(c[1]).max(c[2]).max(0.0);
            let scale = f * cmax;
            if (scale - 1.0).abs() > 1e-6 && mat.metallic < 1.0 {
                if mat.transmission > 0.0 {
                    unmapped.push("specularFactor on a transmissive material".into());
                } else {
                    // Fold the dielectric F0 scale into an equivalent IOR (the R15 Specular IOR Level rule).
                    let ior = mat.ior as f64;
                    let f0 = ((ior - 1.0) / (ior + 1.0)).powi(2) * scale;
                    let r = f0.clamp(0.0, 0.99).sqrt();
                    mat.ior = ((1.0 + r) / (1.0 - r)).max(1.0) as f32;
                }
            }
            if (c[0] - c[1]).abs() > 1e-6 || (c[1] - c[2]).abs() > 1e-6 {
                unmapped.push("specularColorFactor tint".into());
            }
            for t in ["specularTexture", "specularColorTexture"] {
                if e.get(t).is_some() {
                    unmapped.push(t.into());
                }
            }
        }
        if !unmapped.is_empty() {
            self.warnings.push(format!(
                "material '{name}': {} not imported (no NeoBlender equivalent)",
                unmapped.join(", ")
            ));
        }
        let any = maps.base_color.is_some()
            || maps.roughness.is_some()
            || maps.normal.is_some()
            || maps.ao.is_some()
            || maps.emissive.is_some()
            || maps.unlit
            || maps.alpha_test > 0.0;
        if any {
            mat.maps = Some(maps);
        }
        mat
    }

    fn texture(&mut self, mat: &str, slot: &str, info: Option<&Value>, srgb: bool) -> Option<ImageMap> {
        let info = info?;
        let tex_idx = idx(info, "index")?;
        let Some(tex) = arr(&self.json, "textures").get(tex_idx).cloned() else {
            self.warnings
                .push(format!("material '{mat}' {slot}: texture {tex_idx} does not exist"));
            return None;
        };
        let img_idx = match idx(&tex, "source") {
            Some(s) => s,
            None => {
                let what = IMAGE_EXTENSIONS
                    .iter()
                    .find(|(e, _)| ext(&tex, e).is_some())
                    .map_or("an image without a PNG/JPEG source".to_string(), |(e, f)| {
                        format!("{f} only ({e})")
                    });
                self.warnings.push(format!(
                    "material '{mat}' {slot}: texture {tex_idx} is {what}; NeoBlender decodes PNG and JPEG, so the material factors are used instead"
                ));
                return None;
            }
        };
        let path = self.image_path(img_idx, mat, slot)?;
        let sampler = idx(&tex, "sampler").and_then(|s| arr(&self.json, "samplers").get(s).cloned());
        let wrap = |k: &str| match sampler.as_ref().and_then(|s| idx(s, k)).unwrap_or(10497) {
            33071 => 1001,
            33648 => 1002,
            _ => 1000,
        };
        let nearest = sampler.as_ref().and_then(|s| idx(s, "magFilter")) == Some(9728);
        let mut tc = idx(info, "texCoord").unwrap_or(0);
        let mut transform = [1.0f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        if let Some(t) = ext(info, "KHR_texture_transform") {
            let o = nums(t, "offset", [0.0, 0.0]);
            let r = num(t, "rotation", 0.0);
            let s = nums(t, "scale", [1.0, 1.0]);
            let (sin, cos) = r.sin_cos();
            // uv' = T(offset) * R(rotation) * S(scale) * uv, column-major 3x3.
            transform = [
                (cos * s[0]) as f32,
                (-sin * s[0]) as f32,
                0.0,
                (sin * s[1]) as f32,
                (cos * s[1]) as f32,
                0.0,
                o[0] as f32,
                o[1] as f32,
                1.0,
            ];
            if let Some(c) = idx(t, "texCoord") {
                tc = c;
            }
        }
        if tc > 1 {
            self.warnings.push(format!(
                "material '{mat}' {slot}: uses TEXCOORD_{tc}; only TEXCOORD_0/1 are imported, TEXCOORD_0 used"
            ));
            tc = 0;
        }
        Some(ImageMap {
            path,
            transform,
            wrap_s: wrap("wrapS"),
            wrap_t: wrap("wrapT"),
            flip_y: false,
            srgb,
            channel: 0,
            uv_set: tc as u32,
            nearest,
        })
    }

    fn image_path(&mut self, img_idx: usize, mat: &str, slot: &str) -> Option<String> {
        if let Some(p) = self.images.get(&img_idx) {
            return p.clone();
        }
        let img = arr(&self.json, "images").get(img_idx).cloned().unwrap_or(Value::Null);
        let label = img
            .get("name")
            .and_then(Value::as_str)
            .or_else(|| {
                img.get("uri")
                    .and_then(Value::as_str)
                    .filter(|u| !u.starts_with("data:"))
            })
            .map_or(format!("image {img_idx}"), str::to_string);
        let res: Result<String, String> = (|| {
            if let Some(bv) = idx(&img, "bufferView") {
                let bytes = self.view(bv)?.0;
                let kind = image_kind(bytes)?;
                store_embedded_image(bytes, kind)
            } else if let Some(uri) = img.get("uri").and_then(Value::as_str) {
                if uri.starts_with("data:") {
                    let bytes = decode_data_uri(uri)?;
                    let kind = image_kind(&bytes)?;
                    store_embedded_image(&bytes, kind)
                } else {
                    let abs = checked_image_path(self.resolve_uri(uri)?)?;
                    Ok(abs.to_string_lossy().into_owned())
                }
            } else {
                Err("has neither a uri nor a bufferView".into())
            }
        })();
        let out = match res {
            Ok(p) => Some(p),
            Err(e) => {
                self.warnings.push(format!(
                    "material '{mat}' {slot}: image '{label}' {e}; the material factors are used instead"
                ));
                None
            }
        };
        self.images.insert(img_idx, out.clone());
        out
    }
}

// Preserve first-available suffixes even when input names already have
// suffixes. Each base name advances monotonically through occupied slots.
fn unique(base: String, used: &mut HashMap<String, usize>) -> String {
    let Some(mut next) = used.get(&base).copied() else {
        used.insert(base.clone(), 2);
        return base;
    };
    loop {
        let name = format!("{base}_{next}");
        next += 1;
        if let std::collections::hash_map::Entry::Vacant(entry) = used.entry(name) {
            let result = entry.key().clone();
            entry.insert(2);
            used.insert(base, next);
            return result;
        }
    }
}

/// Assign names in declaration order and slots in first-use order for
/// both full imports and inspection. Texture decoding uses the same Doc.
struct MaterialTable {
    definitions: Vec<Value>,
    names: Vec<String>,
    slots: HashMap<usize, usize>,
    values: Vec<Material>,
}

impl MaterialTable {
    fn new(definitions: Vec<Value>) -> Self {
        // Material names, unique.
        let mut used_names = HashMap::new();
        let names = definitions
            .iter()
            .enumerate()
            .map(|(i, m)| {
                let base = m
                    .get("name")
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
                    .map(str::to_string)
                    .unwrap_or_else(|| format!("material_{i}"));
                unique(base, &mut used_names)
            })
            .collect();
        Self {
            definitions,
            names,
            slots: HashMap::new(),
            values: Vec::new(),
        }
    }

    fn resolve(&mut self, doc: &mut Doc<'_>, id: Option<usize>) -> Option<usize> {
        let m = id?;
        let Some(source) = self.definitions.get(m) else {
            doc.warnings.push(format!(
                "primitive references missing material {m}; default material used"
            ));
            return None;
        };
        Some(*self.slots.entry(m).or_insert_with(|| {
            let slot = self.values.len();
            self.values.push(doc.convert_material(source, &self.names[m]));
            slot
        }))
    }
}

/// A primitive as a part mesh: authored normals kept (`source_normals`), or flat normals (glTF's rule for
/// primitives without `NORMAL`) by giving every triangle its own corners.
fn prim_mesh(
    positions: Vec<[f64; 3]>,
    normals: Option<Vec<[f64; 3]>>,
    uv0: Option<Vec<[f64; 2]>>,
    uv1: Option<Vec<[f64; 2]>>,
    tris: Vec<[u32; 3]>,
) -> TriMesh {
    let mut m = match normals {
        Some(n) => TriMesh {
            positions,
            normals: n,
            uvs: uv0.unwrap_or_default(),
            extra_uvs: uv1.unwrap_or_default(),
            indices: tris,
            ..TriMesh::default()
        },
        None => {
            let mut m = TriMesh::default();
            for t in &tris {
                let p = t.map(|i| Vec3::from_array(positions[i as usize]));
                let n = (p[1] - p[0]).cross(p[2] - p[0]).normalized();
                let base = m.positions.len() as u32;
                for &i in t {
                    m.positions.push(positions[i as usize]);
                    m.normals.push(n.to_array());
                    if let Some(u) = &uv0 {
                        m.uvs.push(u[i as usize]);
                    }
                    if let Some(u) = &uv1 {
                        m.extra_uvs.push(u[i as usize]);
                    }
                }
                m.indices.push([base, base + 1, base + 2]);
            }
            m
        }
    };
    m.smooth_angle_deg = 180.0;
    if m.uvs.len() != m.positions.len() {
        m.compute_box_uvs();
    }
    m.source_normals = true;
    m
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};

    const JPEG: &[u8] = include_bytes!("../testdata/solid_8x8.jpg");

    fn temp_dir(name: &str) -> PathBuf {
        static N: AtomicU64 = AtomicU64::new(0);
        let d = std::env::temp_dir().join(format!(
            "nb_gltf_test_{}_{}_{name}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// Minimal RGBA8 PNG (zlib via flate2).
    fn png(w: u32, h: u32, rgba: &[u8]) -> Vec<u8> {
        fn chunk(out: &mut Vec<u8>, kind: &[u8], data: &[u8]) {
            out.extend_from_slice(&(data.len() as u32).to_be_bytes());
            let mut c = kind.to_vec();
            c.extend_from_slice(data);
            out.extend_from_slice(&c);
            out.extend_from_slice(&crc32fast::hash(&c).to_be_bytes());
        }
        let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&w.to_be_bytes());
        ihdr.extend_from_slice(&h.to_be_bytes());
        ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);
        chunk(&mut out, b"IHDR", &ihdr);
        let mut raw = Vec::new();
        for row in rgba.chunks_exact(w as usize * 4) {
            raw.push(0);
            raw.extend_from_slice(row);
        }
        let mut z = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
        z.write_all(&raw).unwrap();
        chunk(&mut out, b"IDAT", &z.finish().unwrap());
        chunk(&mut out, b"IEND", &[]);
        out
    }

    fn glb(json: &Value, bin: &[u8]) -> Vec<u8> {
        let mut j = serde_json::to_vec(json).unwrap();
        while j.len() % 4 != 0 {
            j.push(b' ');
        }
        let mut b = bin.to_vec();
        while b.len() % 4 != 0 {
            b.push(0);
        }
        let total = 12 + 8 + j.len() + 8 + b.len();
        let mut out = Vec::new();
        out.extend_from_slice(&GLB_MAGIC.to_le_bytes());
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&(total as u32).to_le_bytes());
        out.extend_from_slice(&(j.len() as u32).to_le_bytes());
        out.extend_from_slice(&CHUNK_JSON.to_le_bytes());
        out.extend_from_slice(&j);
        out.extend_from_slice(&(b.len() as u32).to_le_bytes());
        out.extend_from_slice(&CHUNK_BIN.to_le_bytes());
        out.extend_from_slice(&b);
        out
    }

    /// Reconstruct the inspection fields independently from the public
    /// full import, including node ranges that share one part.
    fn compare_inspection(bytes: &[u8]) -> GlbInspection {
        let dir = temp_dir("inspection");
        let path = dir.join("scene.glb");
        std::fs::write(&path, bytes).unwrap();
        let scene = neoblender_ir::Scene::default();
        let (asset, motion) = read_back_glb(&path, &scene).unwrap();
        let result = inspect_glb(&path, &scene).unwrap();
        assert_eq!(result.materials, asset.materials);
        assert_eq!(result.animation.issues, motion.issues);
        assert_eq!(result.nodes.len(), asset.nodes.len());
        for (actual, source) in result.nodes.iter().zip(&asset.nodes) {
            assert_eq!(actual.name, source.name);
            assert_eq!(
                actual.material,
                source.tris.first().and_then(|(p, _)| asset.parts[*p].material)
            );
            let mut bounds = neoblender_ir::Aabb::EMPTY;
            let mut count = 0;
            for (p, range) in &source.tris {
                let mesh = &asset.parts[*p].mesh;
                for tri in &mesh.indices[range.clone()] {
                    count += 1;
                    for &i in tri {
                        bounds.expand_point(Vec3::from_array(mesh.positions[i as usize]));
                    }
                }
            }
            assert_eq!(actual.triangles, count);
            assert_eq!(actual.bounds, bounds, "{}", source.name);
        }
        std::fs::remove_dir_all(dir).unwrap();
        result
    }

    /// Binary buffer builder: appends 4-aligned views and returns their (offset, length).
    #[derive(Default)]
    struct Bin(Vec<u8>, Vec<Value>);
    impl Bin {
        fn view(&mut self, bytes: &[u8]) -> usize {
            while self.0.len() % 4 != 0 {
                self.0.push(0);
            }
            self.1
                .push(json!({"buffer": 0, "byteOffset": self.0.len(), "byteLength": bytes.len()}));
            self.0.extend_from_slice(bytes);
            self.1.len() - 1
        }
        fn f32s(&mut self, v: &[f32]) -> usize {
            self.view(&v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>())
        }
    }

    /// A unit quad in the glTF XY plane facing +Z: 4 vertices, 2 triangles.
    fn quad(b: &mut Bin, accessors: &mut Vec<Value>, x0: f32) -> (usize, usize, usize, usize, usize) {
        let pos = [x0, 0., 0., x0 + 1., 0., 0., x0 + 1., 1., 0., x0, 1., 0.];
        let nrm = [0., 0., 1., 0., 0., 1., 0., 0., 1., 0., 0., 1.];
        let uv = [0., 1., 1., 1., 1., 0., 0., 0.];
        let uv1 = [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5];
        let idx: Vec<u8> = [0u16, 1, 2, 0, 2, 3].iter().flat_map(|i| i.to_le_bytes()).collect();
        let mut acc = |bv: usize, ct: u32, n: usize, ty: &str| {
            accessors.push(json!({"bufferView": bv, "componentType": ct, "count": n, "type": ty}));
            accessors.len() - 1
        };
        let p = b.f32s(&pos);
        let p = acc(p, 5126, 4, "VEC3");
        let n = b.f32s(&nrm);
        let n = acc(n, 5126, 4, "VEC3");
        let t = b.f32s(&uv);
        let t = acc(t, 5126, 4, "VEC2");
        let t1 = b.f32s(&uv1);
        let t1 = acc(t1, 5126, 4, "VEC2");
        let i = b.view(&idx);
        let i = acc(i, 5123, 6, "SCALAR");
        (p, n, t, t1, i)
    }

    #[test]
    fn glb_embedded_textures_and_full_material_mapping() {
        let mut b = Bin::default();
        let mut accessors = Vec::new();
        let (p, n, t, t1, i) = quad(&mut b, &mut accessors, 0.0);
        let base_png = png(
            2,
            2,
            &[255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 128],
        );
        let img0 = b.view(&base_png);
        let img1 = b.view(JPEG);
        let gltf = json!({
            "asset": {"version": "2.0"},
            "extensionsUsed": ["KHR_texture_transform", "KHR_materials_emissive_strength", "KHR_materials_ior",
                "KHR_materials_transmission", "KHR_materials_clearcoat", "KHR_materials_volume", "KHR_materials_sheen"],
            "scenes": [{"nodes": [0]}],
            "nodes": [{"mesh": 0, "name": "panel_node"}],
            "meshes": [{"name": "panel", "primitives": [{"attributes": {"POSITION": p, "NORMAL": n, "TEXCOORD_0": t,
                "TEXCOORD_1": t1}, "indices": i, "material": 0}]}],
            "materials": [{
                "name": "Panel Paint",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.5, 0.6, 0.7, 0.8],
                    "baseColorTexture": {"index": 0},
                    "metallicFactor": 0.25, "roughnessFactor": 0.75,
                    "metallicRoughnessTexture": {"index": 1, "extensions": {"KHR_texture_transform":
                        {"offset": [0.25, 0.5], "rotation": std::f64::consts::FRAC_PI_2, "scale": [2.0, 3.0], "texCoord": 1}}}
                },
                "normalTexture": {"index": 1, "scale": 0.5},
                "occlusionTexture": {"index": 1, "strength": 0.7},
                "emissiveTexture": {"index": 0},
                "emissiveFactor": [1.0, 0.5, 0.25],
                "alphaMode": "MASK", "alphaCutoff": 0.3,
                "extensions": {
                    "KHR_materials_emissive_strength": {"emissiveStrength": 4.0},
                    "KHR_materials_ior": {"ior": 1.33},
                    "KHR_materials_transmission": {"transmissionFactor": 0.9, "transmissionTexture": {"index": 0}},
                    "KHR_materials_clearcoat": {"clearcoatFactor": 0.6, "clearcoatRoughnessFactor": 0.2},
                    "KHR_materials_volume": {"thicknessFactor": 0.05, "attenuationDistance": 2.0,
                        "attenuationColor": [0.9, 0.8, 0.7]},
                    "KHR_materials_sheen": {"sheenColorFactor": [1, 1, 1]}
                }
            }],
            "textures": [{"source": 0, "sampler": 0}, {"source": 1, "sampler": 1}],
            "samplers": [{"wrapS": 33071, "wrapT": 33648, "magFilter": 9728}, {}],
            "images": [{"bufferView": img0, "mimeType": "image/png"}, {"bufferView": img1, "mimeType": "image/jpeg"}],
            "accessors": accessors,
            "bufferViews": b.1,
            "buffers": [{"byteLength": b.0.len()}]
        });
        let asset = import_gltf_asset_bytes(&glb(&gltf, &b.0), None).unwrap();
        assert_eq!(asset.parts.len(), 1);
        assert_eq!(asset.parts[0].name, "panel");
        let mesh = &asset.parts[0].mesh;
        assert!(mesh.source_normals);
        assert_eq!(mesh.extra_uvs.len(), 4);
        // glTF +Z normal -> NeoBlender -Y.
        assert!((mesh.normals[0][1] + 1.0).abs() < 1e-9);
        let m = &asset.materials[asset.parts[0].material.unwrap()];
        assert_eq!(m.name, "Panel Paint");
        assert_eq!(m.base_color, [0.5, 0.6, 0.7]);
        assert!((m.alpha - 0.8).abs() < 1e-6);
        assert_eq!((m.metallic, m.roughness), (0.25, 0.75));
        assert_eq!(m.emission, [1.0, 0.5, 0.25]);
        assert_eq!(m.emission_strength, 4.0);
        assert!((m.ior - 1.33).abs() < 1e-6);
        assert!((m.transmission - 0.9).abs() < 1e-6);
        assert!((m.clearcoat - 0.6).abs() < 1e-6 && (m.clearcoat_roughness - 0.2).abs() < 1e-6);
        assert_eq!(m.thickness, Some(0.05));
        assert_eq!(m.attenuation_distance, Some(2.0));
        assert_eq!(m.attenuation_color, Some([0.9, 0.8, 0.7]));
        let maps = m.maps.as_ref().unwrap();
        let base = maps.base_color.as_ref().unwrap();
        assert!(base.srgb && !base.flip_y && base.nearest);
        assert_eq!((base.wrap_s, base.wrap_t), (1001, 1002));
        assert_eq!(std::fs::read(&base.path).unwrap(), base_png);
        let mr = maps.roughness.as_ref().unwrap();
        assert_eq!(maps.metallic.as_ref(), Some(mr));
        assert!(!mr.srgb);
        assert_eq!(mr.uv_set, 1);
        assert_eq!(std::fs::read(&mr.path).unwrap(), JPEG);
        // T(0.25, 0.5) R(90 deg) S(2, 3): u' = 3 v + 0.25, v' = -2 u + 0.5.
        let tr = mr.transform;
        let expect = [0.0, -2.0, 0.0, 3.0, 0.0, 0.0, 0.25, 0.5, 1.0];
        for k in 0..9 {
            assert!((tr[k] - expect[k]).abs() < 1e-6, "transform {tr:?}");
        }
        assert_eq!(maps.normal_scale, [0.5, -0.5]);
        assert!(maps.ao_indirect_only && (maps.ao_strength - 0.7).abs() < 1e-6);
        assert!(maps.emissive.as_ref().unwrap().srgb);
        assert!((maps.alpha_test - 0.3).abs() < 1e-6 && !maps.transparent);
        let w = asset.warnings.join("\n");
        assert!(w.contains("KHR_materials_sheen"), "{w}");
        assert!(w.contains("transmissionTexture"), "{w}");
    }

    #[test]
    fn gltf_external_bin_relative_images_data_uri_and_parts() {
        use base64::Engine;
        let dir = temp_dir("ext");
        std::fs::create_dir_all(dir.join("tex dir")).unwrap();
        let red = png(1, 1, &[255, 0, 0, 255]);
        std::fs::write(dir.join("tex dir/red.png"), &red).unwrap();
        let mut b = Bin::default();
        let mut accessors = Vec::new();
        let q0 = quad(&mut b, &mut accessors, 0.0);
        let q1 = quad(&mut b, &mut accessors, 2.0);
        let q2 = quad(&mut b, &mut accessors, 4.0);
        std::fs::write(dir.join("geo.bin"), &b.0).unwrap();
        let prim = |q: (usize, usize, usize, usize, usize), mat: usize| json!({"attributes": {"POSITION": q.0, "NORMAL": q.1, "TEXCOORD_0": q.2}, "indices": q.4, "material": mat});
        let gltf = json!({
            "asset": {"version": "2.0"},
            "scene": 0,
            "scenes": [{"nodes": [0, 1]}],
            "nodes": [{"mesh": 0, "translation": [0, 0, 1]}, {"mesh": 1, "name": "lamp"}],
            "meshes": [{"name": "body", "primitives": [prim(q0, 0), prim(q1, 1)]}, {"primitives": [prim(q2, 1)]}],
            "materials": [
                {"name": "paint", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}},
                {"name": "glass", "pbrMetallicRoughness": {"baseColorTexture": {"index": 1}}, "alphaMode": "BLEND"}
            ],
            "textures": [{"source": 0}, {"source": 1}],
            "images": [
                {"uri": "tex%20dir/red.png"},
                {"uri": format!("data:image/jpeg;base64,{}", base64::engine::general_purpose::STANDARD.encode(JPEG))}
            ],
            "accessors": accessors,
            "bufferViews": b.1,
            "buffers": [{"byteLength": b.0.len(), "uri": "geo.bin"}]
        });
        let path = dir.join("asset.gltf");
        std::fs::write(&path, serde_json::to_vec(&gltf).unwrap()).unwrap();
        let asset = import_gltf_asset(&path).unwrap();
        let names: Vec<&str> = asset.parts.iter().map(|p| p.name.as_str()).collect();
        assert_eq!(names, ["body_paint", "body_glass", "lamp"]);
        // Node translation (glTF +Y-up z = 1) -> NeoBlender y = -1.
        assert!((asset.parts[0].mesh.positions[0][1] + 1.0).abs() < 1e-9);
        let mat = |i: usize| &asset.materials[asset.parts[i].material.unwrap()];
        assert_eq!(asset.parts[1].material, asset.parts[2].material);
        let red_path = &mat(0).maps.as_ref().unwrap().base_color.as_ref().unwrap().path;
        assert_eq!(
            Path::new(red_path),
            std::fs::canonicalize(dir.join("tex dir/red.png")).unwrap()
        );
        let glass = mat(1).maps.as_ref().unwrap();
        assert!(glass.transparent);
        assert_eq!(std::fs::read(&glass.base_color.as_ref().unwrap().path).unwrap(), JPEG);
        assert!(asset.warnings.is_empty(), "{:?}", asset.warnings);
        // Merged: every triangle tagged with its part.
        let (merged, tri_part) = asset.merged();
        assert_eq!(merged.indices.len(), 6);
        assert_eq!(tri_part, [0, 0, 1, 1, 2, 2]);
        // The legacy single-mesh import reads the same file.
        let legacy = crate::import_mesh(&path).unwrap();
        assert_eq!(legacy.indices.len(), 6);
    }

    #[test]
    fn extension_errors_warnings_and_untrusted_uris() {
        let mut b = Bin::default();
        let mut accessors = Vec::new();
        let q = quad(&mut b, &mut accessors, 0.0);
        let base = |extra: Value| {
            let mut g = json!({
                "asset": {"version": "2.0"},
                "scenes": [{"nodes": [0]}],
                "nodes": [{"mesh": 0}],
                "meshes": [{"name": "m", "primitives": [{"attributes": {"POSITION": q.0, "TEXCOORD_0": q.2,
                    "COLOR_0": q.1}, "indices": q.4, "material": 0}]}],
                "materials": [{"name": "mat", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}},
                    "normalTexture": {"index": 1}, "emissiveTexture": {"index": 2}}],
                "textures": [
                    {"extensions": {"EXT_texture_webp": {"source": 0}}},
                    {"source": 1},
                    {"source": 2}
                ],
                "images": [{"uri": "a.webp"}, {"uri": "../outside.png"}, {"uri": "/etc/hosts"}],
                "accessors": accessors.clone(),
                "bufferViews": b.1.clone(),
                "buffers": [{"byteLength": b.0.len()}]
            });
            for (k, v) in extra.as_object().unwrap() {
                g[k] = v.clone();
            }
            glb(&g, &b.0)
        };
        let err = import_gltf_asset_bytes(
            &base(json!({"extensionsRequired": ["KHR_draco_mesh_compression"],
                "extensionsUsed": ["KHR_draco_mesh_compression"]})),
            None,
        )
        .unwrap_err();
        assert!(
            err.contains("KHR_draco_mesh_compression") && err.contains("compression off"),
            "{err}"
        );
        let err = import_gltf_asset_bytes(&base(json!({"extensionsRequired": ["EXT_made_up"]})), None).unwrap_err();
        assert!(err.contains("EXT_made_up"), "{err}");
        let dir = temp_dir("untrusted");
        let a = super::import_gltf_asset_bytes(
            &base(json!({"extensionsUsed": ["EXT_texture_webp", "EXT_made_up", "KHR_lights_punctual"]})),
            Some(&dir),
        )
        .unwrap();
        let w = a.warnings.join("\n");
        for needle in [
            "EXT_made_up",
            "KHR_lights_punctual",
            "baseColorTexture: texture 0 is WebP only (EXT_texture_webp)",
            "normalTexture: image '../outside.png' path leaves the asset's folder",
            "emissiveTexture: image '/etc/hosts' absolute paths are not read",
            "COLOR_0",
        ] {
            assert!(w.contains(needle), "missing '{needle}' in:\n{w}");
        }
        assert!(a.materials[0].maps.is_none());
        // Missing NORMAL: flat normals (glTF rule), still authored.
        let m = &a.parts[0].mesh;
        assert!(m.source_normals && m.positions.len() == 6);
    }

    fn textured_scene(materials: impl IntoIterator<Item = Material>) -> Vec<u8> {
        use neoblender_ir::{Scene, SceneObject, Transform};
        let mut scene = Scene::new();
        let mut quad = TriMesh::new(
            vec![[0., 0., 0.], [1., 0., 0.], [1., 0., 1.], [0., 0., 1.]],
            vec![[0, 1, 2], [0, 2, 3]],
        );
        quad.uvs = vec![[0., 0.], [1., 0.], [1., 1.], [0., 1.]];
        quad.extra_uvs = quad.uvs.clone();
        for (i, m) in materials.into_iter().enumerate() {
            let id = format!("o{i}");
            scene.meshes.insert(id.clone(), quad.clone());
            scene.materials.insert(m.name.clone(), m.clone());
            scene.objects.insert(
                id.clone(),
                SceneObject {
                    id: id.clone(),
                    mesh_id: id,
                    material_id: m.name.clone(),
                    transform: Transform {
                        translation: [i as f64 * 2.0, 0.0, 0.0],
                        ..Transform::IDENTITY
                    },
                    parent: None,
                    rig_attach: None,
                    visible: true,
                    collection: "Scene".into(),
                    tags: vec![],
                },
            );
        }
        crate::export_glb_bytes(&scene).unwrap()
    }

    #[test]
    fn textured_materials_round_trip_through_glb_export() {
        let dir = temp_dir("roundtrip");
        let png_path = dir.join("base.png");
        std::fs::write(&png_path, png(2, 1, &[255, 0, 0, 255, 0, 0, 255, 255])).unwrap();
        let jpg_path = dir.join("rm.jpg");
        std::fs::write(&jpg_path, JPEG).unwrap();
        let map = |p: &Path, srgb: bool, flip_y: bool, transform: [f32; 9]| ImageMap {
            path: p.to_string_lossy().into_owned(),
            transform,
            wrap_s: 1000,
            wrap_t: 1001,
            flip_y,
            srgb,
            channel: 0,
            uv_set: 0,
            nearest: false,
        };
        let (s30, c30) = (0.5f32, 0.75f32.sqrt());
        // KHR-style T(0.1, 0.2) R(30 deg) S(2, 0.5).
        let tr = [c30 * 2.0, -s30 * 2.0, 0.0, s30 * 0.5, c30 * 0.5, 0.0, 0.1, 0.2, 1.0];
        let id = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let mut gl = Material::preset("studio_clay");
        gl.name = "gltf_style".into();
        gl.maps = Some(MaterialMaps {
            base_color: Some(map(&png_path, true, false, tr)),
            roughness: Some(map(&jpg_path, false, false, id)),
            metallic: Some(map(&jpg_path, false, false, id)),
            normal: Some(map(&jpg_path, false, false, id)),
            normal_scale: [0.7, -0.7],
            ao: Some(map(&jpg_path, false, false, id)),
            ao_strength: 0.5,
            alpha_test: 0.4,
            ..MaterialMaps::default()
        });
        let mut three = Material::preset("studio_clay");
        three.name = "three_style".into();
        three.maps = Some(MaterialMaps {
            base_color: Some(map(&png_path, true, true, id)),
            normal: Some(map(&jpg_path, false, true, id)),
            normal_scale: [1.0, 1.0],
            transparent: true,
            ..MaterialMaps::default()
        });
        let bytes = textured_scene([gl, three]);
        let a = import_gltf_asset_bytes(&bytes, None).unwrap();
        let by_name = |n: &str| a.materials.iter().find(|m| m.name == n).unwrap().maps.clone().unwrap();
        // Where a map samples the image (after its transform and flip), for comparing conventions.
        let at = |m: &ImageMap, uv: [f32; 2]| {
            let t = m.transform;
            let (u, v) = (t[0] * uv[0] + t[3] * uv[1] + t[6], t[1] * uv[0] + t[4] * uv[1] + t[7]);
            [u, if m.flip_y { 1.0 - v } else { v }]
        };
        let g = by_name("gltf_style");
        let b0 = g.base_color.as_ref().unwrap();
        assert_eq!(std::fs::read(&b0.path).unwrap(), std::fs::read(&png_path).unwrap());
        for k in 0..9 {
            assert!((b0.transform[k] - tr[k]).abs() < 1e-5, "{:?}", b0.transform);
        }
        assert_eq!((b0.wrap_s, b0.wrap_t), (1000, 1001));
        assert_eq!(g.normal_scale, [0.7, -0.7]);
        assert!((g.ao_strength - 0.5).abs() < 1e-6 && (g.alpha_test - 0.4).abs() < 1e-6);
        assert_eq!(std::fs::read(&g.roughness.as_ref().unwrap().path).unwrap(), JPEG);
        let t = by_name("three_style");
        assert!(t.transparent);
        let (orig, back) = (map(&png_path, true, true, id), t.base_color.clone().unwrap());
        assert!(!back.flip_y);
        for uv in [[0.0, 0.0], [0.25, 0.75], [1.0, 0.5]] {
            let (p, q) = (at(&orig, uv), at(&back, uv));
            assert!((p[0] - q[0]).abs() < 1e-6 && (p[1] - q[1]).abs() < 1e-6, "{p:?} {q:?}");
        }
        // flip_y normal map (+dP/dv green) comes back as glTF style with the v flip in the transform.
        assert_eq!(t.normal_scale, [1.0, -1.0]);
        assert!(t.normal.as_ref().unwrap().transform[4] < 0.0);
    }

    fn pixels(map: &Option<ImageMap>) -> Vec<u8> {
        let src = std::fs::read(&map.as_ref().unwrap().path).unwrap();
        neoblender_image::decode_image(&src).unwrap().rgba
    }

    #[test]
    fn obj_separate_maps_reach_the_glb_in_their_own_channels() {
        let dir = temp_dir("mtl_pack");
        for (name, texels) in [
            ("base", [31, 122, 246, 255, 92, 86, 1, 127]),
            ("alpha", [10, 0, 150, 255, 255, 128, 0, 0]),
            ("rough", [255, 16, 0, 0, 255, 192, 1, 1]),
            ("metal", [111, 15, 235, 0, 137, 2, 65, 1]),
        ] {
            std::fs::write(dir.join(name), png(2, 1, &texels)).unwrap();
        }
        std::fs::write(
            dir.join("metal.mtl"),
            "newmtl mapped\nKd 1 1 1\nd 0.6\nmap_Kd base\nmap_d alpha\nmap_Pr rough\nmap_Pm metal\n\
             newmtl scale\nmap_Pr rough\nmap_Pm metal\nmap_d alpha\nPr 0.3\nPm 0\n",
        )
        .unwrap();
        let obj = dir.join("tile.obj");
        std::fs::write(
            &obj,
            "mtllib metal.mtl\nv 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\n\
             usemtl mapped\nf 1/1 2/2 3/3\nusemtl scale\nf 1/1 3/3 4/4\n",
        )
        .unwrap();
        let asset = crate::import_asset(&obj).unwrap();
        assert!(asset.warnings.is_empty(), "{:?}", asset.warnings);
        let bytes = textured_scene(asset.materials);
        let doc = Doc::parse(&bytes, None).unwrap();
        // Shared MR pair plus base with alpha and white with alpha.
        assert_eq!(doc.json["images"].as_array().unwrap().len(), 3);
        let imported = import_gltf_asset_bytes(&bytes, None).unwrap();
        let find = |name: &str| imported.materials.iter().find(|m| m.name == name).unwrap();
        let mapped = find("mapped");
        assert_eq!((mapped.metallic, mapped.roughness, mapped.alpha), (1., 1., 0.6));
        let maps = mapped.maps.as_ref().unwrap();
        assert!(maps.transparent && maps.alpha.is_none());
        assert_eq!(pixels(&maps.base_color), [31, 122, 246, 0, 92, 86, 1, 64]);
        assert_eq!(pixels(&maps.roughness), [255, 16, 235, 255, 255, 192, 65, 255]);
        assert_eq!(
            maps.roughness.as_ref().unwrap().path,
            maps.metallic.as_ref().unwrap().path
        );
        assert!(maps.roughness.as_ref().unwrap().transform[4] < 0.);
        let scale = find("scale");
        assert_eq!((scale.roughness, scale.metallic), (0.3, 0.));
        assert_eq!(
            pixels(&scale.maps.as_ref().unwrap().base_color),
            [255, 255, 255, 0, 255, 255, 255, 128]
        );
    }

    #[test]
    fn glb_resamples_linear_data_preserves_uv1_and_isolates_missing_channels() {
        let dir = temp_dir("packing");
        let create = |name: &str, w: u32, h: u32, data: &[u8]| {
            let path = dir.join(name);
            std::fs::write(&path, png(w, h, data)).unwrap();
            ImageMap {
                path: path.to_string_lossy().into_owned(),
                transform: [2., 0., 0., 0., 0.5, 0., 0.1, 0.2, 1.],
                wrap_s: 1001,
                wrap_t: 1002,
                nearest: false,
                uv_set: 1,
                channel: 0,
                flip_y: false,
                srgb: false,
            }
        };
        let rough = create("rough", 2, 1, &[0, 0, 1, 255, 0, 255, 2, 255]);
        let mut metal = create("metal", 1, 2, &[0, 0, 55, 255, 0, 0, 99, 255]);
        metal.flip_y = true;
        let mut missing = metal.clone();
        missing.path.push_str(".missing");
        let mut mismatch = metal.clone();
        mismatch.uv_set = 0;
        let linear = create("gray", 1, 1, &[0, 128, 255, 172]);
        let mut alpha = linear.clone();
        alpha.srgb = true;
        let mut materials = Vec::new();
        for (name, r, m) in [
            ("pair", Some(rough.clone()), Some(metal.clone())),
            (
                "flipped",
                Some(rough.clone()),
                Some(ImageMap {
                    flip_y: false,
                    ..metal.clone()
                }),
            ),
            ("incompatible", Some(rough.clone()), Some(mismatch)),
            ("broken", Some(rough.clone()), Some(missing)),
            ("rough", Some(rough.clone()), None),
            ("metal", None, Some(metal.clone())),
            ("linear", Some(rough.clone()), Some(create("wide", 4, 1, &[120; 16]))),
        ] {
            let mut mat = Material::preset("studio_clay");
            mat.name = name.into();
            mat.maps = Some(MaterialMaps {
                base_color: Some(linear.clone()),
                alpha: Some(alpha.clone()),
                alpha_test: 0.35,
                roughness: r,
                metallic: m,
                ..MaterialMaps::default()
            });
            materials.push(mat);
        }
        let bytes = textured_scene(materials);
        let imported = import_gltf_asset_bytes(&bytes, None).unwrap();
        let maps = |name: &str| {
            imported
                .materials
                .iter()
                .find(|m| m.name == name)
                .unwrap()
                .maps
                .as_ref()
                .unwrap()
        };
        let pair = maps("pair");
        let m = pair.roughness.as_ref().unwrap();
        assert_eq!(
            (m.uv_set, m.wrap_s, m.wrap_t, m.nearest, m.transform),
            (1, 1001, 1002, false, rough.transform)
        );
        assert_eq!(pair.alpha_test, 0.35);
        // Color input was linear. Alpha comes from the linearized green channel.
        assert_eq!(pixels(&pair.base_color), [0, 188, 255, 37]);
        assert_eq!(
            pixels(&pair.roughness),
            [255, 0, 99, 255, 255, 255, 99, 255, 255, 0, 55, 255, 255, 255, 55, 255]
        );
        assert_eq!(pixels(&maps("flipped").roughness)[2], 55);
        for name in ["incompatible", "broken", "rough"] {
            assert_eq!(
                pixels(&maps(name).roughness),
                [255, 0, 255, 255, 255, 255, 255, 255],
                "{name}"
            );
        }
        assert_eq!(pixels(&maps("metal").metallic), [255, 255, 55, 255, 255, 255, 99, 255]);
        let data = pixels(&maps("linear").roughness);
        assert_eq!(
            data.chunks_exact(4).map(|p| p[1]).collect::<Vec<_>>(),
            [0, 64, 191, 255]
        );
    }

    #[test]
    fn obj_with_mtl_materials_maps_and_parts() {
        let dir = temp_dir("obj");
        std::fs::create_dir_all(dir.join("tex dir")).unwrap();
        std::fs::write(dir.join("tex dir/albedo.png"), png(1, 1, &[10, 20, 30, 255])).unwrap();
        std::fs::write(dir.join("nrm.jpg"), JPEG).unwrap();
        std::fs::write(
            dir.join("m.mtl"),
            "newmtl red\nKd 0.8 0.1 0.1\nNs 250\nd 0.5\nKs 0.5 0.5 0.5\nmap_Kd -s 2 3 -o 0.5 0 tex dir\\albedo.png\n\
             map_Bump -bm 0.4 nrm.jpg\nmap_Ks spec.png\n\
             newmtl lamp\nKd 1 1 1\nKe 2 1.5 1\nNi 1.33\nPr 0.2\nPm 1\nmap_Kd missing.png\n",
        )
        .unwrap();
        std::fs::write(
            dir.join("m.obj"),
            "mtllib m.mtl\nv 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nvn 0 0 1\n\
             usemtl red\nf 1/1/1 2/2/1 3/3/1\nusemtl lamp\nf 1/1/1 3/3/1 4/4/1\nusemtl ghost\nf 2/2/1 3/3/1 4/4/1\n",
        )
        .unwrap();
        let a = crate::import_asset(&dir.join("m.obj")).unwrap();
        let names: Vec<&str> = a.parts.iter().map(|p| p.name.as_str()).collect();
        assert_eq!(names, ["red", "lamp", "ghost"]);
        assert!(a.parts[0].mesh.source_normals);
        assert_eq!(a.parts[2].material, None);
        let red = &a.materials[a.parts[0].material.unwrap()];
        assert_eq!(red.base_color, [0.8, 0.1, 0.1]);
        assert!((red.roughness - 0.5).abs() < 1e-6 && (red.alpha - 0.5).abs() < 1e-6);
        let maps = red.maps.as_ref().unwrap();
        let kd = maps.base_color.as_ref().unwrap();
        assert!(kd.flip_y && kd.srgb && kd.path.ends_with("albedo.png"));
        assert_eq!(kd.transform, [2.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.5, 0.0, 1.0]);
        assert_eq!(maps.normal_scale, [0.4, 0.4]);
        assert!(!maps.normal.as_ref().unwrap().srgb);
        let lamp = &a.materials[a.parts[1].material.unwrap()];
        assert_eq!((lamp.emission, lamp.emission_strength), ([2.0, 1.5, 1.0], 1.0));
        assert!((lamp.ior - 1.33).abs() < 1e-6 && (lamp.roughness - 0.2).abs() < 1e-6 && lamp.metallic == 1.0);
        assert!(lamp.maps.is_none());
        let w = a.warnings.join("\n");
        for needle in ["map_Ks", "missing.png", "usemtl 'ghost'"] {
            assert!(w.contains(needle), "missing '{needle}' in:\n{w}");
        }
    }

    #[test]
    fn quantized_sparse_morph_and_skin_warning() {
        let mut b = Bin::default();
        // KHR_mesh_quantization: normalized SHORT positions (one triangle), u16 indices.
        let pos: Vec<u8> = [0i16, 0, 0, 0, 32767, 0, 0, 0, 0, 32767, 0, 0]
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        let pv = b.view(&pos);
        // Sparse morph target: vertex 2 moves by +1 in z.
        let sidx = b.view(&2u16.to_le_bytes());
        let sval = b.f32s(&[0.0, 0.0, 1.0]);
        let gltf = json!({
            "asset": {"version": "2.0"},
            "extensionsRequired": ["KHR_mesh_quantization"],
            "extensionsUsed": ["KHR_mesh_quantization"],
            "scenes": [{"nodes": [0]}],
            "nodes": [{"mesh": 0, "skin": 0}, {"name": "joint"}],
            "skins": [{"joints": [1]}],
            "animations": [{"channels": [], "samplers": []}],
            "meshes": [{"weights": [0.5], "primitives": [{"attributes": {"POSITION": 0},
                "targets": [{"POSITION": 1}]}]}],
            "accessors": [
                {"bufferView": pv, "componentType": 5122, "normalized": true, "count": 3, "type": "VEC3",
                    "byteOffset": 0},
                {"componentType": 5126, "count": 3, "type": "VEC3",
                    "sparse": {"count": 1, "indices": {"bufferView": sidx, "componentType": 5123},
                        "values": {"bufferView": sval}}}
            ],
            "bufferViews": b.1,
            "buffers": [{"byteLength": b.0.len()}]
        });
        // Strided SHORT VEC3 elements are 6 bytes; set byteStride 8 like real quantized files.
        let mut g = gltf;
        g["bufferViews"][pv]["byteStride"] = json!(8);
        compare_inspection(&glb(&g, &b.0));
        let a = import_gltf_asset_bytes(&glb(&g, &b.0), None).unwrap();
        let p = &a.parts[0].mesh.positions;
        // glTF (x, y, z) -> NeoBlender (x, -z, y). Vertex 1 = (1, 0, 0); vertex 2 = (0, 1, 0) plus the morph
        // delta 0.5 * (0, 0, 1) -> (0, -0.5, 1).
        let close = |a: [f64; 3], b: [f64; 3]| (0..3).all(|k| (a[k] - b[k]).abs() < 1e-9);
        assert!(close(p[1], [1.0, 0.0, 0.0]) && close(p[2], [0.0, -0.5, 1.0]), "{p:?}");
        let w = a.warnings.join("\n");
        assert!(w.contains("skin") && w.contains("animation"), "{w}");
    }

    /// Nodes record where each mesh instance's triangles went (instances of one mesh share a part), and
    /// `gltf_facts` counts every instance, image and skin without decoding geometry.
    #[test]
    fn nodes_and_facts_of_an_instanced_textured_scene() {
        use neoblender_ir::{Scene, SceneObject, Transform};
        let dir = temp_dir("nodes");
        let png_path = dir.join("albedo.png");
        std::fs::write(&png_path, png(8, 4, &[200; 8 * 4 * 4])).unwrap();
        let jpg_path = dir.join("normal.jpg");
        std::fs::write(&jpg_path, JPEG).unwrap();
        let map = |p: &Path| ImageMap {
            path: p.to_string_lossy().into_owned(),
            transform: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            wrap_s: 1000,
            wrap_t: 1000,
            flip_y: false,
            srgb: true,
            channel: 0,
            uv_set: 0,
            nearest: false,
        };
        let mut tex = Material::preset("studio_clay");
        tex.name = "tex".into();
        tex.maps = Some(MaterialMaps {
            base_color: Some(map(&png_path)),
            normal: Some(map(&jpg_path)),
            ..MaterialMaps::default()
        });
        let mut scene = Scene::new();
        scene.materials.insert("tex".into(), tex);
        let mut quad = TriMesh::new(
            vec![[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]],
            vec![[0, 1, 2], [0, 2, 3]],
        );
        quad.uvs = vec![[0., 0.], [1., 0.], [1., 1.], [0., 1.]];
        scene.meshes.insert("quad".into(), quad);
        scene.meshes.insert(
            "tri".into(),
            TriMesh::new(vec![[0., 0., 0.], [1., 0., 0.], [0., 0., 1.]], vec![[0, 1, 2]]),
        );
        let obj = |id: &str, mesh: &str, mat: &str, x: f64, parent: Option<&str>, visible: bool| SceneObject {
            id: id.into(),
            mesh_id: mesh.into(),
            material_id: mat.into(),
            transform: Transform {
                translation: [x, 0.0, 0.0],
                ..Transform::IDENTITY
            },
            parent: parent.map(str::to_string),
            rig_attach: None,
            visible,
            collection: "Scene".into(),
            tags: vec![],
        };
        for (i, id) in ["a", "b", "c"].iter().enumerate() {
            scene
                .objects
                .insert(id.to_string(), obj(id, "quad", "tex", i as f64 * 2.0, None, true));
        }
        scene
            .objects
            .insert("grp".into(), obj("grp", "quad", "studio_clay", 0.0, None, false));
        scene
            .objects
            .insert("d".into(), obj("d", "tri", "studio_clay", 10.0, Some("grp"), true));
        let bytes = crate::export_glb_bytes(&scene).unwrap();
        compare_inspection(&bytes);
        let a = import_gltf_asset_bytes(&bytes, None).unwrap();
        let names: Vec<&str> = a.nodes.iter().map(|n| n.name.as_str()).collect();
        assert_eq!(names, ["a", "b", "c", "grp", "d"]);
        // The three quads are one part (6 tris), each instance a range of it; the hidden parent is an empty node.
        let quad_part = a.nodes[0].tris[0].0;
        assert_eq!(a.parts[quad_part].mesh.indices.len(), 6);
        let ranges: Vec<_> = a.nodes[..3].iter().map(|n| n.tris.clone()).collect();
        assert_eq!(
            ranges,
            [
                vec![(quad_part, 0..2)],
                vec![(quad_part, 2..4)],
                vec![(quad_part, 4..6)]
            ]
        );
        assert!(a.nodes[3].tris.is_empty());
        assert_eq!(a.nodes[4].tris.len(), 1);
        // Each range holds its own instance's vertices (b sits 2 m along x).
        let p = &a.parts[quad_part].mesh;
        let xs: Vec<f64> = p.indices[2..4]
            .iter()
            .flatten()
            .map(|&i| p.positions[i as usize][0])
            .collect();
        assert!(xs.iter().all(|&x| (2.0..=3.0 + 1e-9).contains(&x)), "{xs:?}");

        let f = gltf_facts(&bytes, None).unwrap();
        let inst: Vec<(&str, usize, usize)> = f
            .instances
            .iter()
            .map(|i| (i.node.as_str(), i.primitives.len(), i.primitives[0].triangles))
            .collect();
        assert_eq!(inst, [("a", 1, 2), ("b", 1, 2), ("c", 1, 2), ("d", 1, 1)]);
        assert_eq!(f.instances[0].primitives[0].vertices, 4);
        assert_eq!(f.instances[0].primitives[0].influences, 0);
        let imgs: Vec<(Option<(u32, u32)>, Vec<String>)> = f.images.iter().map(|i| (i.size, i.slots.clone())).collect();
        assert_eq!(
            imgs,
            [
                (Some((8, 4)), vec!["baseColorTexture".to_string()]),
                (Some((8, 8)), vec!["normalTexture".to_string()])
            ]
        );
        assert!(f.skin_joints.is_empty());
        assert_eq!(
            image_size(include_bytes!("../testdata/progressive_16x16.jpg")),
            Some((16, 16))
        );
        assert_eq!(image_size(b"GIF89a"), None);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn packed_indices_ignore_incomplete_or_nonfinite_faces_and_use_real_positions() {
        let mut bin = Bin::default();
        // Prefix and suffix words are outside both accessors. The vertices
        // far from the origin are unused or belong to discarded triangles.
        let positions = [
            [0., 0., 0.],
            [2., 0., 0.],
            [0., 4., 0.],
            [1., 0., 3.],
            [700., 0., 0.],
            [f32::NAN, 0., 0.],
            [0., f32::INFINITY, 0.],
            [-900., 0., 0.],
        ];
        let mut xyz = vec![98.];
        xyz.extend_from_slice(positions.as_flattened());
        xyz.push(99.);
        let p = bin.f32s(&xyz);
        let indices = [42u32, 4, 2, 5, 0, 1, 2, 1, 2, 3, 6, 4, 0, 4, 1, u32::MAX, 7, 7, 7];
        let i = bin.view(indices.map(u32::to_le_bytes).as_flattened());
        let sp = bin.view(&[1]);
        let delta = bin.f32s(&[20., 0., 0.]);
        let mut file = json!({
            "asset":{"version":"2.0"},
            "nodes":[
                {"mesh":0,"scale":[-1,1,2],"translation":[10,20,30]},
                {"mesh":0,"scale":[-1,1,2],"translation":[-1,0,0]}
            ],
            "materials":[{"name":"discarded"},{"name":"kept"}],
            "meshes":[{"primitives":[
                {"attributes":{"POSITION":0},"indices":1,"material":0},
                {"attributes":{"POSITION":0},"indices":2,"material":1}
            ]}],
            "accessors":[
                {"bufferView":p,"byteOffset":4,"componentType":5126,"count":8,"type":"VEC3","min":[0,0,0],"max":[1,1,1]},
                {"bufferView":i,"byteOffset":4,"componentType":5125,"count":3,"type":"SCALAR"},
                {"bufferView":i,"byteOffset":4,"componentType":5125,"count":17,"type":"SCALAR"}
            ],
            "bufferViews":bin.1,"buffers":[{"byteLength":bin.0.len()}]
        });
        let actual = compare_inspection(&glb(&file, &bin.0));
        assert_eq!(actual.materials.len(), 1);
        assert_eq!(actual.materials[0].name, "kept");
        assert!(actual.nodes.iter().all(|n| n.triangles == 2 && n.material == Some(0)));
        assert_eq!(actual.nodes[0].bounds.min.to_array(), [8., -36., 20.]);
        assert_eq!(actual.nodes[0].bounds.max.to_array(), [10., -30., 24.]);
        assert_eq!(actual.nodes[1].bounds.min.to_array(), [-3., -6., 0.]);

        // The very same rigid primitive with a sparse override must go
        // through the general decoder and measure the substituted point.
        file["accessors"][0]["sparse"] = json!({
            "count":1,"indices":{"bufferView":sp,"componentType":5121},"values":{"bufferView":delta}
        });
        let sparse = compare_inspection(&glb(&file, &bin.0));
        assert_eq!(sparse.nodes[0].bounds.min.to_array(), [-10., -36., 20.]);
    }

    #[test]
    fn inspection_blocks_match_the_full_import_and_reject_broken_views() {
        let mut b = Bin::default();
        b.view(&[7, 8, 9]); // a byte of padding before the large view
        let skip = 4 << 20;
        let mut positions = vec![55; skip];
        for p in [0.0f32, 0., 0., 1., 0., 0., 0., 1., 0.] {
            positions.extend_from_slice(&p.to_le_bytes());
        }
        let pos = b.view(&positions);
        let ix = b.view(&[0, 0, 1, 0, 2, 0]); // two bytes of padding
        let time = b.f32s(&[0., 1.]);
        let motion = b.f32s(&[0., 0., 0., 2., 3., 4.]);
        let file = json!({
            "asset":{"version":"2.0"},
            "scenes":[{"nodes":[0,1]}],
            "nodes":[{"mesh":0,"name":"a"},{"mesh":0,"name":"b","translation":[10,2,3]}],
            "materials":[{"name":"clay"}],
            "meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1,"material":0}]}],
            "animations":[{
                "samplers":[{"input":2,"output":3}],
                "channels":[{"sampler":0,"target":{"node":0,"path":"translation"}}]
            }],
            "accessors":[
                {"bufferView":pos,"componentType":5126,"count":3,"type":"VEC3","byteOffset":skip},
                {"bufferView":ix,"componentType":5123,"count":3,"type":"SCALAR"},
                {"bufferView":time,"componentType":5126,"count":2,"type":"SCALAR"},
                {"bufferView":motion,"componentType":5126,"count":2,"type":"VEC3"}
            ],
            "bufferViews":b.1,"buffers":[{"byteLength":b.0.len()}]
        });
        let bytes = glb(&file, &b.0);
        let dir = temp_dir("inspection_blocks");
        let path = dir.join("scene.glb");
        std::fs::write(&path, &bytes).unwrap();
        let opened = || {
            let mut handle = std::fs::File::open(&path).unwrap();
            inspection::read_blocks(&mut handle, &mut Vec::new(), Some(&dir)).unwrap()
        };
        let blocks = opened().unwrap();
        assert_eq!(blocks.buffers.len(), 3);
        let original = Doc::parse(&bytes, Some(&dir)).unwrap();
        for i in 0..b.1.len() {
            assert!(blocks.view(i).unwrap() == original.view(i).unwrap());
        }
        assert_eq!(blocks.accessor(3).unwrap(), original.accessor(3).unwrap());
        let result = compare_inspection(&bytes);
        assert_eq!(result.nodes[1].bounds.max.to_array(), [11., -3., 3.]);
        assert_eq!(result.animation.file_channels, 1);

        let scene = neoblender_ir::Scene::default();
        let errors = |data: &[u8], segmented: bool| {
            std::fs::write(&path, data).unwrap();
            assert_eq!(opened().is_some(), segmented);
            let full = read_back_glb(&path, &scene).unwrap_err();
            assert_eq!(inspect_glb(&path, &scene).unwrap_err(), full);
        };
        errors(&bytes[..bytes.len() - 1], false);
        for (pointer, bad, segmented) in [
            ("/bufferViews/1/byteOffset", json!(u64::MAX), false),
            ("/bufferViews/2/buffer", json!(1), false),
            ("/accessors/0/byteOffset", json!(skip + 1), true),
            ("/accessors/1/count", json!(4), true),
        ] {
            let mut malformed = file.clone();
            *malformed.pointer_mut(pointer).unwrap() = bad;
            errors(&glb(&malformed, &b.0), segmented);
        }
        let mut overlapping = file;
        overlapping["bufferViews"][0]["byteLength"] = json!(20);
        let bytes = glb(&overlapping, &b.0);
        std::fs::write(&path, &bytes).unwrap();
        assert!(opened().is_none());
        compare_inspection(&bytes);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn inspection_measures_indexed_geometry_and_preserves_import_errors() {
        let mut bin = Bin::default();
        let mut acc = Vec::new();
        let (p, n, t, t1, ix) = quad(&mut bin, &mut acc, 0.);
        // The second triangle has a bad index. Its far-away fourth vertex
        // and the deliberately wrong accessor bounds must both be ignored.
        bin.0[36..40].copy_from_slice(&90_000f32.to_le_bytes());
        let last = bin.0.len();
        bin.0[last - 2..].copy_from_slice(&77u16.to_le_bytes());
        acc[p]["max"] = json!([1e9, 1e9, 1e9]);
        let file = json!({
            "asset":{"version":"2.0"},
            "scenes":[{"nodes":[0,3,4]}],
            "nodes":[
                {"name":"group","children":[1,2],"rotation":[0,0,0.38268343236509,0.92387953251129]},
                {"mesh":0,"translation":[1,2,3]},
                {"mesh":0,"translation":[-3,4,7]},
                {"mesh":0,"scale":[-1,2,1]},
                {"mesh":0,"matrix":[1,0,0,0.5,0,1,0,0,0,0,1,0,7,0,0,1]}
            ],
            "materials":[{"name":"metal"},{"name":"metal"}],
            "meshes":[{"primitives":[
                {"attributes":{"POSITION":p,"NORMAL":n,"TEXCOORD_0":t,"TEXCOORD_1":t1},"indices":ix,"material":1},
                {"attributes":{"POSITION":p},"indices":ix,"material":0}
            ]}],
            "accessors":acc,"bufferViews":bin.1,"buffers":[{"byteLength":bin.0.len()}]
        });
        let bytes = glb(&file, &bin.0);
        let result = compare_inspection(&bytes);
        assert_eq!(result.materials.len(), 2);
        assert_ne!(result.materials[0].name, result.materials[1].name);
        assert_eq!(result.nodes[0].triangles, 0);
        assert!(result.nodes[1..]
            .iter()
            .all(|node| node.triangles == 2 && node.material == Some(0)));
        assert_eq!(result.nodes[3].bounds.min.to_array(), [-1., 0., 0.]);
        assert_eq!(result.nodes[3].bounds.max.to_array(), [0., 0., 2.]);

        // Mix a packed primitive with the non-indexed fallback in one
        // node. Both must contribute to the same bounds and slot order.
        let mut mixed = file.clone();
        mixed["meshes"][0]["primitives"][1]
            .as_object_mut()
            .unwrap()
            .remove("indices");
        let combined = compare_inspection(&glb(&mixed, &bin.0));
        assert_eq!(combined.materials, result.materials);
        assert_eq!(combined.nodes[1].triangles, 2);
        assert_eq!(combined.nodes[1].bounds, result.nodes[1].bounds);

        let dir = temp_dir("broken-inspection");
        let path = dir.join("broken.glb");
        let scene = neoblender_ir::Scene::default();
        let errors = || {
            let full = read_back_glb(&path, &scene).unwrap_err();
            assert_eq!(inspect_glb(&path, &scene).unwrap_err(), full);
        };
        errors(); // missing path
        std::fs::write(&path, &bytes[..bytes.len() - 4]).unwrap();
        errors();
        for (pointer, bad) in [
            ("/nodes/2/mesh", json!(99)),
            ("/meshes/0/primitives/0/attributes/NORMAL", json!(999)),
            ("/meshes/0/primitives/0/attributes/TEXCOORD_1", json!(999)),
            ("/accessors/1/type", json!("VEC2")),
            ("/accessors/2/type", json!("SCALAR")),
            ("/accessors/4/count", json!(MAX_ELEMENTS + 1)),
            ("/bufferViews/0/byteLength", json!(1)),
            ("/bufferViews/1/byteLength", json!(47)),
            ("/bufferViews/2/byteLength", json!(31)),
            ("/bufferViews/3/byteOffset", json!(u64::MAX)),
            ("/bufferViews/4/byteLength", json!(11)),
        ] {
            let mut malformed = file.clone();
            *malformed.pointer_mut(pointer).unwrap() = bad;
            std::fs::write(&path, glb(&malformed, &bin.0)).unwrap();
            errors();
        }
        let mut malformed = file.clone();
        malformed["accessors"][ix]["byteOffset"] = json!(u64::MAX);
        std::fs::write(&path, glb(&malformed, &bin.0)).unwrap();
        errors();
        // Match the decoder's early exit on an empty position stream.
        malformed["accessors"][p]["count"] = json!(0);
        let empty = compare_inspection(&glb(&malformed, &bin.0));
        assert!(empty.nodes.iter().all(|node| node.triangles == 0));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn shared_accessors_remain_local_to_each_pose_and_instance() {
        let mut bin = Bin::default();
        let mut acc = Vec::new();
        let (p, n, t, t1, ix) = quad(&mut bin, &mut acc, 0.);
        let delta = bin.f32s(&[0., 0., 1.].repeat(4));
        let morph = acc.len();
        acc.push(json!({"bufferView":delta,"componentType":5126,"count":4,"type":"VEC3"}));
        let nodes: Vec<_> = (0..9)
            .map(|i| {
                json!({
                    "name":format!("wall_{i}"),"mesh":0,
                    "scale":[if i%2==0 {1} else {-1},1,1],
                    "translation":[i*2,0,0], "weights":[(i%4) as f32*0.25]
                })
            })
            .collect();
        let doc = json!({
            "asset":{"version":"2.0"},
            "scenes":[{"nodes":(0..9).collect::<Vec<_>>()}],"nodes":nodes,
            "meshes":[{"name":"panel","primitives":[{
                "attributes":{"POSITION":p,"NORMAL":n,"TEXCOORD_0":t,"TEXCOORD_1":t1,"COLOR_0":p},
                "targets":[{"POSITION":morph}],"indices":ix
            }]}],
            "accessors":acc,"bufferViews":bin.1,"buffers":[{"byteLength":bin.0.len()}]
        });
        let bytes = glb(&doc, &bin.0);
        compare_inspection(&bytes);
        let result = import_gltf_asset_bytes(&bytes, None).unwrap();
        assert_eq!(result.warnings.len(), 1);
        assert!(result.warnings[0].contains("COLOR_0"));
        assert_eq!(result.parts.len(), 1);
        let mesh = &result.parts[0].mesh;
        for i in 0..9 {
            let start = (4 * i) as u32;
            let sign = if i % 2 == 0 { 1. } else { -1. };
            assert_eq!(
                mesh.positions[4 * i + 1],
                y_to_z([2. * i as f64 + sign, 0., (i % 4) as f64 * 0.25])
            );
            let face = if sign > 0. {
                [start, start + 1, start + 2]
            } else {
                [start, start + 2, start + 1]
            };
            assert_eq!(mesh.indices[2 * i], face);
            assert_eq!(mesh.normals[4 * i], y_to_z([0., 0., 1.]));
            assert_eq!(mesh.uvs[4 * i + 1], [1., 1.]);
            assert_eq!(mesh.extra_uvs[4 * i], [0.5, 0.5]);
            assert_eq!(result.nodes[i].tris, [(0, 2 * i..2 * i + 2)]);
        }
    }

    #[test]
    fn geometry_cache_charges_copies_and_stops_at_capacity() {
        let mut cache = Accessors::<u32>::default();
        let limit = Accessors::<u32>::MAX_BYTES;
        cache.bytes = limit - 8;
        let mut calls = 0;
        for i in 0..5 {
            let mut v = cache
                .get(3, || {
                    calls += 1;
                    Ok(vec![13, 8])
                })
                .unwrap();
            assert_eq!(v, [13, 8]);
            v[1] = 99;
            assert_eq!(cache.bytes, if i == 0 { limit - 8 } else { limit });
        }
        assert_eq!(calls, 2);
        for _ in 0..3 {
            assert_eq!(
                cache
                    .get(4, || {
                        calls += 1;
                        Ok(vec![0])
                    })
                    .unwrap(),
                [0]
            );
        }
        assert_eq!(calls, 5);
        assert_eq!(cache.bytes, limit);
    }

    #[test]
    fn grouped_merge_matches_concatenating_stable_material_buckets() {
        let mut src = ImportedAsset::default();
        let slots = [Some(2), None, Some(0), Some(1)];
        for i in 0..273 {
            let mut part = TriMesh::new(
                vec![[i as f64, 0., 0.], [i as f64, 2., 0.], [i as f64, 0., 1.]],
                vec![[2, 1, 0]],
            );
            part.smooth_angle_deg = 25. + i as f64;
            part.source_normals = i % 7 != 1;
            if i % 3 == 0 {
                part.uvs.clear();
            }
            if i % 5 == 0 {
                part.extra_uvs = vec![[i as f64, 1.]; 3];
            }
            if i % 13 == 0 {
                part.normals.clear();
            }
            src.parts.push(ImportedPart {
                name: i.to_string(),
                mesh: part,
                material: slots[i % 4],
            });
        }
        let (out, ids, materials) = src.merged_by_material();
        assert_eq!(materials, slots);
        let mut reference = ImportedAsset::default();
        for slot in slots {
            let group = ImportedAsset {
                parts: src.parts.iter().filter(|p| p.material == slot).cloned().collect(),
                ..Default::default()
            };
            reference.parts.push(ImportedPart {
                name: String::new(),
                mesh: group.merged().0,
                material: slot,
            });
        }
        let (expected, expected_ids) = reference.merged();
        assert_eq!(ids, expected_ids);
        assert_eq!(
            serde_json::to_vec(&out).unwrap(),
            serde_json::to_vec(&expected).unwrap()
        );
    }

    #[test]
    fn name_suffixes_skip_names_used_explicitly_or_indirectly() {
        let mut used = HashMap::new();
        let names = [
            "panel", "panel_2", "panel", "panel_3", "panel_5", "panel", "panel", "panel_2", "panel",
        ];
        assert_eq!(
            names.map(|s| unique(s.into(), &mut used)),
            [
                "panel",
                "panel_2",
                "panel_3",
                "panel_3_2",
                "panel_5",
                "panel_4",
                "panel_6",
                "panel_2_2",
                "panel_7"
            ]
        );
    }

    #[test]
    fn interleaved_obj_slots_keep_continuations_first_use_and_node_ranges() {
        let dir = temp_dir("interleaved");
        let path = dir.join("mesh.obj");
        std::fs::write(dir.join("mesh.mtl"), "newmtl a\nKd 1 0 0\nnewmtl b\nKd 0 1 0\n").unwrap();
        let obj = "mtllib mesh.mtl\r\nv 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\ng group\nf -4 -3 -2\n\
            o left\nusemtl b\nf 1 2 \\\r\n3 4 # two\nusemtl a\nf 1 2 4\no right\nusemtl b\nf 1 3 4\n\
            o left\nusemtl b\nf 4 2 1\ng ignored\nusemtl a\nf 2 3 4 \\";
        std::fs::write(&path, obj).unwrap();
        let a = crate::import_asset(&path).unwrap();
        let parts: Vec<_> = a
            .parts
            .iter()
            .map(|p| (p.name.as_str(), p.mesh.indices.len()))
            .collect();
        assert_eq!(parts, [("mesh", 1), ("b", 4), ("a", 2)]);
        assert_eq!(a.parts[1].mesh.indices, [[0, 1, 2], [0, 2, 3], [0, 2, 3], [3, 1, 0]]);
        assert_eq!(a.nodes.len(), 3);
        assert_eq!(a.nodes[0].tris, [(0, 0..1)]);
        assert_eq!(a.nodes[1].tris, [(1, 0..2), (2, 0..1), (1, 3..4), (2, 1..2)]);
        assert_eq!(a.nodes[2].tris, [(1, 2..3)]);
    }

    #[test]
    fn obj_repeated_positions_keep_uv_and_normal_seams() {
        let dir = temp_dir("obj_seams");
        let path = dir.join("creases.obj");
        std::fs::write(
            &path,
            "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\n\
             vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nvt 0.75 0.25\nvn 0 0 2\nvn 0 -3 0\n\
             f 1/1/1 2/2/1 3/3/1\nf 1/5/1 3/3/1 4/4/1\nv 0 0 1\n\
             f 1/1/2 2/2/2 5/3/2\nf -5/5/1 4/4/1 5/3/2\n",
        )
        .unwrap();
        let asset = crate::import_asset(&path).unwrap();
        let m = &asset.parts[0].mesh;
        assert!(m.source_normals);
        assert_eq!(m.indices, [[0, 1, 2], [3, 2, 4], [5, 6, 7], [3, 4, 7]]);
        assert_eq!(m.positions.len(), 8);
        assert_eq!(m.positions[0], m.positions[3]);
        assert_eq!(m.positions[3], m.positions[5]);
        assert_eq!(m.uvs[0], [0., 0.]);
        assert_eq!(m.uvs[3], [0.75, 0.25]);
        assert_eq!(m.normals[3], [0., 0., 1.]);
        assert_eq!(m.normals[5], [0., -1., 0.]);
        // The first face emits no triangles. Its unused position must
        // not survive the single-material fast path.
        std::fs::write(&path, "v 50 50 50\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 1 2\nf 4 2 3\n").unwrap();
        let asset = crate::import_asset(&path).unwrap();
        let m = &asset.parts[0].mesh;
        assert_eq!(m.positions, [[0., 1., 0.], [0., 0., 0.], [1., 0., 0.]]);
        assert_eq!(m.indices, [[0, 1, 2]]);
    }

    #[test]
    fn obj_objects_become_nodes() {
        let dir = temp_dir("objnodes");
        let p = dir.join("m.obj");
        std::fs::write(&dir.join("m.mtl"), "newmtl red\nKd 1 0 0\nnewmtl blue\nKd 0 0 1\n").unwrap();
        std::fs::write(
            &p,
            "mtllib m.mtl\nv 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\n\
             o first\nusemtl red\nf 1 2 3\nf 1 3 4\n\
             o second\nusemtl blue\nf 1 2 3\n\
             o third\nusemtl red\nf 1 2 4\n",
        )
        .unwrap();
        let a = crate::import_asset(&p).unwrap();
        let nodes: Vec<(&str, Vec<(usize, std::ops::Range<usize>)>)> =
            a.nodes.iter().map(|n| (n.name.as_str(), n.tris.clone())).collect();
        assert_eq!(
            nodes,
            [
                ("first", vec![(0, 0..2)]),
                ("second", vec![(1, 0..1)]),
                ("third", vec![(0, 2..3)])
            ]
        );
        let _ = std::fs::remove_dir_all(dir);
    }
}
