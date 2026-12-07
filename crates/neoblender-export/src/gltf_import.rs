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

use crate::glb::{mat4_det3, node_local_mat4, y_to_z};
use neoblender_ir::{ImageMap, Mat4, Material, MaterialMaps, TriMesh, Vec3};
use serde_json::Value;
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::path::{Component, Path, PathBuf};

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
}

impl ImportedAsset {
    /// All parts concatenated into one mesh (part order), with the part index of every triangle.
    pub fn merged(&self) -> (TriMesh, Vec<u32>) {
        let any_uv1 = self.parts.iter().any(|p| !p.mesh.extra_uvs.is_empty());
        let mut out = TriMesh {
            smooth_angle_deg: self.parts.first().map_or(180.0, |p| p.mesh.smooth_angle_deg),
            source_normals: !self.parts.is_empty(),
            ..TriMesh::default()
        };
        let mut tri_part = Vec::new();
        for (i, p) in self.parts.iter().enumerate() {
            let m = &p.mesh;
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

struct Doc<'a> {
    json: Value,
    buffers: Vec<Cow<'a, [u8]>>,
    base_dir: Option<PathBuf>,
    warnings: Vec<String>,
    warned: HashSet<String>,
    /// Resolved image paths (`None`: unusable, already warned).
    images: HashMap<usize, Option<String>>,
}

/// One triangulated primitive instance in NeoBlender world space.
struct Prim {
    mesh_idx: usize,
    node_idx: usize,
    material: Option<usize>,
    positions: Vec<[f64; 3]>,
    normals: Option<Vec<[f64; 3]>>,
    uv0: Option<Vec<[f64; 2]>>,
    uv1: Option<Vec<[f64; 2]>>,
    tris: Vec<[u32; 3]>,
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

impl<'a> Doc<'a> {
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
        let mut doc = Doc {
            json,
            buffers: Vec::new(),
            base_dir: base_dir.map(Path::to_path_buf),
            warnings: Vec::new(),
            warned: HashSet::new(),
            images: HashMap::new(),
        };
        let buffers: Vec<Value> = arr(&doc.json, "buffers").to_vec();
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

    fn warn(&mut self, msg: String) {
        if self.warned.insert(msg.clone()) {
            self.warnings.push(msg);
        }
    }

    /// A relative URI resolved against the asset folder; absolute paths, remote URLs and paths leaving the
    /// folder are refused (an untrusted asset must not read arbitrary files).
    fn resolve_uri(&self, uri: &str) -> Result<PathBuf, String> {
        let decoded = String::from_utf8(percent_decode(uri)).map_err(|_| "URI is not UTF-8".to_string())?;
        if decoded.contains("://") || decoded.starts_with("file:") {
            return Err("remote / file: URIs are not read".into());
        }
        let rel = Path::new(&decoded);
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
        let base = self
            .base_dir
            .as_ref()
            .ok_or("relative URI, but the asset was read from memory (no folder)")?;
        Ok(base.join(rel))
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

    /// An accessor as flat f64 components (normalized integers mapped to [0,1] / [-1,1]; sparse substitution
    /// applied), plus its component count per element.
    fn accessor(&self, acc_idx: usize) -> Result<(Vec<f64>, usize), String> {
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
        if let Some(bv) = idx(acc, "bufferView") {
            let (data, stride) = self.view(bv)?;
            let stride = stride.unwrap_or(elem).max(elem);
            let off = idx(acc, "byteOffset").unwrap_or(0);
            if count > 0 {
                let last = (count - 1)
                    .checked_mul(stride)
                    .and_then(|x| x.checked_add(off))
                    .and_then(|x| x.checked_add(elem));
                if last.is_none_or(|l| l > data.len()) {
                    return Err(format!("Accessor {acc_idx} exceeds its bufferView"));
                }
            }
            for i in 0..count {
                let o = off + i * stride;
                for c in 0..ncomp {
                    out[i * ncomp + c] = read(data, o + c * csize);
                }
            }
        }
        if let Some(sp) = acc.get("sparse") {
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
            self.warn(format!("glTF extension {e}: {why}"));
        }
        Ok(())
    }

    // -----------------------------------------------------------------------------------------
    // Geometry
    // -----------------------------------------------------------------------------------------

    fn primitives(&mut self) -> Result<Vec<Prim>, String> {
        let nodes: Vec<Value> = arr(&self.json, "nodes").to_vec();
        let meshes: Vec<Value> = arr(&self.json, "meshes").to_vec();
        if nodes.is_empty() || meshes.is_empty() {
            return Ok(Vec::new());
        }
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
        let mut stack: Vec<(usize, Mat4, usize)> = roots.iter().rev().map(|&r| (r, Mat4::IDENTITY, 0)).collect();
        let mut visits = 0usize;
        while let Some((ni, parent, depth)) = stack.pop() {
            visits += 1;
            if ni >= nodes.len() || worlds[ni].is_some() || depth > 512 || visits > 4 * nodes.len() + 16 {
                continue; // invalid index, cycle / DAG re-visit (glTF node graphs are strict trees), too deep
            }
            let node = &nodes[ni];
            let world = parent.mul(&node_local_mat4(node));
            worlds[ni] = Some(world);
            if let Some(mi) = idx(node, "mesh") {
                instances.push((ni, mi, idx(node, "skin"), world));
            }
            for c in arr(node, "children").iter().rev().filter_map(|x| x.as_u64()) {
                stack.push((c as usize, world, depth + 1));
            }
        }
        let skins: Vec<Value> = arr(&self.json, "skins").to_vec();
        let n_anim = arr(&self.json, "animations").len();
        if n_anim > 0 {
            self.warn(format!(
                "{n_anim} animation(s) not imported (geometry is in the file's static pose)"
            ));
        }
        let n_cam = arr(&self.json, "cameras").len();
        if n_cam > 0 {
            self.warn(format!("{n_cam} camera(s) not imported"));
        }
        let mut out = Vec::new();
        let (mut skipped_lines, mut bad_tris) = (0usize, 0usize);
        for (ni, mi, skin, world) in instances {
            let mesh = meshes.get(mi).ok_or_else(|| format!("Invalid mesh index {mi}"))?;
            let mesh_name = mesh.get("name").and_then(Value::as_str).unwrap_or("").to_string();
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
                    let label = sk.get("name").and_then(Value::as_str).unwrap_or(&mesh_name).to_string();
                    self.warn(format!(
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
                        self.warn(format!(
                            "mesh '{mesh_name}': a Draco-compressed primitive has no fallback geometry and was skipped"
                        ));
                    }
                    continue;
                };
                let mut pos = self.vec3s(pos_acc)?;
                if pos.is_empty() {
                    continue;
                }
                let n_verts = pos.len();
                let mut nrm = match idx(attrs, "NORMAL") {
                    Some(a) => Some(self.vec3s(a)?).filter(|v| v.len() == n_verts),
                    None => None,
                };
                let uv0 = match idx(attrs, "TEXCOORD_0") {
                    Some(a) => Some(self.vec2s(a)?).filter(|v| v.len() == n_verts),
                    None => None,
                };
                let uv1 = match idx(attrs, "TEXCOORD_1") {
                    Some(a) => Some(self.vec2s(a)?).filter(|v| v.len() == n_verts),
                    None => None,
                };
                if attrs.get("COLOR_0").is_some() {
                    self.warn(format!(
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
                        for (p, d) in pos.iter_mut().zip(self.vec3s(a)?) {
                            for k in 0..3 {
                                p[k] += w * d[k];
                            }
                        }
                    }
                    if let (Some(a), Some(ns)) = (idx(target, "NORMAL"), nrm.as_mut()) {
                        for (n, d) in ns.iter_mut().zip(self.vec3s(a)?) {
                            for k in 0..3 {
                                n[k] += w * d[k];
                            }
                        }
                    }
                }
                let flat: Vec<u32> = match idx(prim, "indices") {
                    Some(a) => self.accessor(a)?.0.into_iter().map(|x| x as u32).collect(),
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
                let mut out_pos = Vec::with_capacity(n_verts);
                let mut out_nrm = Vec::with_capacity(n_verts);
                let mut neg = 0usize;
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
                    out_pos.push(y_to_z(m.transform_point(Vec3::from_array(pos[i])).to_array()));
                    if let Some(ns) = &nrm {
                        out_nrm.push(y_to_z(m.transform_normal(Vec3::from_array(ns[i])).to_array()));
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
                tris.retain(|t| t.iter().all(|&i| out_pos[i as usize].iter().all(|x| x.is_finite())));
                bad_tris += before - tris.len();
                if tris.is_empty() {
                    continue;
                }
                out.push(Prim {
                    mesh_idx: mi,
                    node_idx: ni,
                    material: idx(prim, "material"),
                    positions: out_pos,
                    normals: nrm.is_some().then_some(out_nrm),
                    uv0,
                    uv1,
                    tris,
                });
            }
        }
        if skipped_lines > 0 {
            self.warn(format!("{skipped_lines} point / line primitive(s) skipped"));
        }
        if bad_tris > 0 {
            self.warn(format!(
                "{bad_tris} triangle(s) with out-of-range indices or non-finite positions dropped"
            ));
        }
        Ok(out)
    }

    // -----------------------------------------------------------------------------------------
    // Asset: parts + materials
    // -----------------------------------------------------------------------------------------

    fn build_asset(mut self, prims: Vec<Prim>) -> Result<ImportedAsset, String> {
        let nodes: Vec<Value> = arr(&self.json, "nodes").to_vec();
        let meshes: Vec<Value> = arr(&self.json, "meshes").to_vec();
        let materials_json: Vec<Value> = arr(&self.json, "materials").to_vec();
        // Material names, unique.
        let mut used_names = HashSet::new();
        let mat_names: Vec<String> = materials_json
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
        // Distinct materials per mesh (to decide whether part names carry the material).
        let mut mesh_mats: HashMap<usize, HashSet<Option<usize>>> = HashMap::new();
        for p in &prims {
            mesh_mats.entry(p.mesh_idx).or_default().insert(p.material);
        }
        let mut asset = ImportedAsset::default();
        let mut mat_map: HashMap<usize, usize> = HashMap::new();
        let mut part_of: HashMap<(usize, Option<usize>), usize> = HashMap::new();
        let mut part_names = HashSet::new();
        for p in prims {
            let mat = match p.material {
                Some(m) if m < materials_json.len() => Some(match mat_map.get(&m) {
                    Some(&i) => i,
                    None => {
                        let converted = self.convert_material(&materials_json[m], &mat_names[m]);
                        asset.materials.push(converted);
                        mat_map.insert(m, asset.materials.len() - 1);
                        asset.materials.len() - 1
                    }
                }),
                Some(m) => {
                    self.warn(format!(
                        "primitive references missing material {m}; default material used"
                    ));
                    None
                }
                None => None,
            };
            let mesh = prim_mesh(p.positions, p.normals, p.uv0, p.uv1, p.tris);
            match part_of.get(&(p.mesh_idx, p.material)) {
                Some(&i) => {
                    let (merged, _) = ImportedAsset {
                        parts: vec![
                            asset.parts[i].clone(),
                            ImportedPart {
                                name: String::new(),
                                mesh,
                                material: mat,
                            },
                        ],
                        ..Default::default()
                    }
                    .merged();
                    asset.parts[i].mesh = merged;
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
                    let name = match (several, p.material.and_then(|m| mat_names.get(m))) {
                        (true, Some(mn)) => format!("{base}_{mn}"),
                        (true, None) => format!("{base}_default"),
                        _ => base,
                    };
                    part_of.insert((p.mesh_idx, p.material), asset.parts.len());
                    asset.parts.push(ImportedPart {
                        name: unique(name, &mut part_names),
                        mesh,
                        material: mat,
                    });
                }
            }
        }
        asset.warnings = self.warnings;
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
            self.warn(format!(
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
            self.warn(format!("material '{mat}' {slot}: texture {tex_idx} does not exist"));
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
                self.warn(format!(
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
            self.warn(format!(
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
                    let p = self.resolve_uri(uri)?;
                    let mut head = [0u8; 16];
                    let n = {
                        use std::io::Read;
                        let mut f = std::fs::File::open(&p).map_err(|e| format!("cannot be read ({e})"))?;
                        f.read(&mut head).map_err(|e| format!("cannot be read ({e})"))?
                    };
                    image_kind(&head[..n])?;
                    let abs = std::fs::canonicalize(&p).unwrap_or(p);
                    Ok(abs.to_string_lossy().into_owned())
                }
            } else {
                Err("has neither a uri nor a bufferView".into())
            }
        })();
        let out = match res {
            Ok(p) => Some(p),
            Err(e) => {
                self.warn(format!(
                    "material '{mat}' {slot}: image '{label}' {e}; the material factors are used instead"
                ));
                None
            }
        };
        self.images.insert(img_idx, out.clone());
        out
    }
}

fn unique(base: String, used: &mut HashSet<String>) -> String {
    let mut name = base.clone();
    let mut k = 2;
    while !used.insert(name.clone()) {
        name = format!("{base}_{k}");
        k += 1;
    }
    name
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
