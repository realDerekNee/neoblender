use crate::text_mesh::{fixed6, Rows};
use flate2::write::DeflateEncoder;
use flate2::Compression;
use neoblender_ir::{EvaluatedFrame, Mat4, Material, Scene, Units};
use std::collections::{BTreeMap, HashMap};
use std::io::Write as IoWrite;
use std::path::Path;

use crate::mesh_pose;

#[cfg(not(target_arch = "wasm32"))]
mod package;
#[cfg(not(target_arch = "wasm32"))]
mod verify;
#[cfg(not(target_arch = "wasm32"))]
pub use verify::{verify_3mf_at, VerifiedBuild};

/// Standard IEEE 802.3 CRC-32 (reflected polynomial 0xEDB88320), as used by ZIP.
#[cfg(test)]
pub(crate) fn crc32_ieee(data: &[u8]) -> u32 {
    crc32fast::hash(data)
}

struct ZipEntryRecord {
    name: &'static str,
    crc32: u32,
    method: u16,
    compressed_size: u32,
    uncompressed_size: u32,
    local_header_offset: u32,
}

// Large model XML is a single DEFLATE stream. At a sync-flush boundary
// the next block can start on a byte boundary with no history references.
// Use a fresh dictionary for each block and finish only the final block.
// Bound scratch space by a batch, independent of the full model size.
const CHUNK: usize = 256 * 1024;
const BATCH: usize = 8 * CHUNK;

struct XmlSink<'a> {
    archive: &'a mut Vec<u8>,
    pending: Vec<u8>,
    crc: crc32fast::Hasher,
    size: u32,
}

fn compress_part(data: &[u8], last: bool) -> std::io::Result<Vec<u8>> {
    let mut encoder = DeflateEncoder::new(Vec::with_capacity(data.len() / 8), Compression::new(4));
    encoder.write_all(data)?;
    if last {
        encoder.finish()
    } else {
        encoder.flush()?;
        Ok(std::mem::take(encoder.get_mut()))
    }
}

impl XmlSink<'_> {
    fn encode(&mut self, last: bool) -> std::io::Result<()> {
        let len = self.pending.len();
        if len <= CHUNK {
            self.archive.extend_from_slice(&compress_part(&self.pending, last)?);
        } else {
            use rayon::prelude::*;
            let pieces: Vec<_> = self
                .pending
                .par_chunks(CHUNK)
                .enumerate()
                .map(|(i, part)| compress_part(part, last && (i + 1) * CHUNK >= len))
                .collect();
            for piece in pieces {
                self.archive.extend_from_slice(&piece?);
            }
        }
        self.pending.clear();
        Ok(())
    }
}

impl IoWrite for XmlSink<'_> {
    fn write(&mut self, mut input: &[u8]) -> std::io::Result<usize> {
        let size = input.len();
        self.size = u32::try_from(size)
            .ok()
            .and_then(|n| self.size.checked_add(n))
            .ok_or_else(|| std::io::Error::other("3MF entry exceeds ZIP32 size limit"))?;
        self.crc.update(input);
        while !input.is_empty() {
            let n = input.len().min(BATCH - self.pending.len());
            self.pending.extend_from_slice(&input[..n]);
            input = &input[n..];
            if self.pending.len() == BATCH {
                self.encode(false)?;
            }
        }
        Ok(size)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        if !self.pending.is_empty() {
            self.encode(false)?;
        }
        Ok(())
    }
}

fn write_entry(
    out: &mut Vec<u8>,
    name: &'static str,
    fill: impl FnOnce(&mut Rows<XmlSink<'_>>) -> std::io::Result<()>,
) -> std::io::Result<ZipEntryRecord> {
    let limit = || std::io::Error::other("3MF archive exceeds ZIP32 size limit");
    let local_header_offset = u32::try_from(out.len()).map_err(|_| limit())?;
    // Raw DEFLATE, fixed timestamp (1980-01-01). Patch CRC and sizes
    // after finishing the stream, with no extra ZIP data descriptor.
    out.extend_from_slice(&0x0403_4B50u32.to_le_bytes());
    for word in [20u16, 0, 8, 0, 0x0021] {
        out.extend_from_slice(&word.to_le_bytes());
    }
    let patch = out.len();
    out.extend_from_slice(&[0; 12]);
    out.extend_from_slice(&(name.len() as u16).to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(name.as_bytes());
    let start = out.len();
    let mut rows = Rows::new(XmlSink {
        archive: out,
        pending: Vec::new(),
        crc: crc32fast::Hasher::new(),
        size: 0,
    });
    fill(&mut rows)?;
    let mut sink = rows.finish()?;
    sink.encode(true)?;
    let out = sink.archive;
    let crc32 = sink.crc.finalize();
    let compressed_size = u32::try_from(out.len() - start).map_err(|_| limit())?;
    let uncompressed_size = sink.size;
    out[patch..patch + 4].copy_from_slice(&crc32.to_le_bytes());
    out[patch + 4..patch + 8].copy_from_slice(&compressed_size.to_le_bytes());
    out[patch + 8..patch + 12].copy_from_slice(&uncompressed_size.to_le_bytes());
    Ok(ZipEntryRecord {
        name,
        crc32,
        method: 8,
        compressed_size,
        uncompressed_size,
        local_header_offset,
    })
}

fn build_zip(fill: impl FnOnce(&mut Rows<XmlSink<'_>>) -> std::io::Result<()>) -> std::io::Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut records = Vec::with_capacity(3);
    for (name, content) in [("[Content_Types].xml", CONTENT_TYPES_XML), ("_rels/.rels", RELS_XML)] {
        records.push(write_entry(&mut out, name, |rows| {
            rows.row()?.extend_from_slice(content.as_bytes());
            Ok(())
        })?);
    }
    records.push(write_entry(&mut out, "3D/3dmodel.model", fill)?);
    let cd_offset =
        u32::try_from(out.len()).map_err(|_| std::io::Error::other("3MF archive exceeds ZIP32 size limit"))?;

    // Central Directory Headers (PK\x01\x02)
    for rec in &records {
        let name_bytes = rec.name.as_bytes();
        out.extend_from_slice(&0x0201_4B50u32.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes()); // version made by
        out.extend_from_slice(&20u16.to_le_bytes()); // version needed
        out.extend_from_slice(&0u16.to_le_bytes()); // flags
        out.extend_from_slice(&rec.method.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // mod time
        out.extend_from_slice(&0x0021u16.to_le_bytes()); // mod date
        out.extend_from_slice(&rec.crc32.to_le_bytes());
        out.extend_from_slice(&rec.compressed_size.to_le_bytes());
        out.extend_from_slice(&rec.uncompressed_size.to_le_bytes());
        out.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // extra len
        out.extend_from_slice(&0u16.to_le_bytes()); // file comment len
        out.extend_from_slice(&0u16.to_le_bytes()); // disk number start
        out.extend_from_slice(&0u16.to_le_bytes()); // internal file attrs
        out.extend_from_slice(&0u32.to_le_bytes()); // external file attrs
        out.extend_from_slice(&rec.local_header_offset.to_le_bytes());
        out.extend_from_slice(name_bytes);
    }

    let cd_size = (out.len() - (cd_offset as usize)) as u32;
    let total_entries = records.len() as u16;

    // End of Central Directory Record (PK\x05\x06)
    out.extend_from_slice(&0x0605_4B50u32.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // disk number
    out.extend_from_slice(&0u16.to_le_bytes()); // start disk
    out.extend_from_slice(&total_entries.to_le_bytes());
    out.extend_from_slice(&total_entries.to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_offset.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // comment len

    Ok(out)
}

fn xml_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            '\t' => out.push_str("&#9;"),
            '\n' => out.push_str("&#10;"),
            '\r' => out.push_str("&#13;"),
            '\0'..='\u{1F}' | '\u{FFFE}' | '\u{FFFF}' => out.push('\u{FFFD}'),
            _ => out.push(c),
        }
    }
    out
}

fn units_to_3mf(units: Units) -> &'static str {
    match units {
        Units::Millimeters => "millimeter",
        Units::Centimeters => "centimeter",
        Units::Meters => "meter",
        Units::Inches => "inch",
        Units::Feet => "foot",
    }
}

fn finite(v: f64) -> f64 {
    if v.is_finite() {
        v
    } else {
        0.
    }
}

fn write_3mf_transform(out: &mut Vec<u8>, m: &Mat4) {
    // 3MF stores the affine row-vector 4x3 matrix in this order.
    for (i, v) in m.cols.iter().flat_map(|col| col[..3].iter().copied()).enumerate() {
        if i != 0 {
            out.push(b' ');
        }
        fixed6(out, if v.abs() < 1e-12 { 0. } else { finite(v) });
    }
}

fn format_srgb_hex(mat: &Material) -> String {
    let r = (mat.base_color[0].clamp(0.0, 1.0) * 255.0).round() as u8;
    let g = (mat.base_color[1].clamp(0.0, 1.0) * 255.0).round() as u8;
    let b = (mat.base_color[2].clamp(0.0, 1.0) * 255.0).round() as u8;
    if mat.alpha < 0.99 {
        let a = (mat.alpha.clamp(0.0, 1.0) * 255.0).round() as u8;
        format!("#{:02X}{:02X}{:02X}{:02X}", r, g, b, a)
    } else {
        format!("#{:02X}{:02X}{:02X}", r, g, b)
    }
}

const CONTENT_TYPES_XML: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>
</Types>
"#;

const RELS_XML: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>
</Relationships>
"#;

/// Build a complete `.3mf` ZIP archive in memory.
pub fn export_3mf_bytes(scene: &Scene) -> Result<Vec<u8>, String> {
    export_3mf_bytes_at(scene, None)
}

/// Encode the selected pose without expanding rigid instances.
pub fn export_3mf_bytes_at(scene: &Scene, frame: Option<&EvaluatedFrame>) -> Result<Vec<u8>, String> {
    build_zip(|rows| write_xml(rows, scene, frame)).map_err(|e| format!("3MF ZIP error: {e}"))
}

fn write_xml(rows: &mut Rows<XmlSink<'_>>, scene: &Scene, frame: Option<&EvaluatedFrame>) -> std::io::Result<()> {
    let unit_str = units_to_3mf(scene.units);

    // Collect materials used by visible objects
    let mut mats_ordered: BTreeMap<String, Material> = BTreeMap::new();
    for obj in scene.objects.values() {
        if obj.visible && scene.meshes.contains_key(&obj.mesh_id) && !obj.material_id.is_empty() {
            mats_ordered.entry(obj.material_id.clone()).or_insert_with(|| {
                scene
                    .materials
                    .get(&obj.material_id)
                    .cloned()
                    .unwrap_or_else(|| Material::preset(&obj.material_id))
            });
        }
    }

    let mut mat_pindex: HashMap<String, usize> = HashMap::new();
    let has_materials = !mats_ordered.is_empty();
    let base_mat_res_id: u32 = 1;
    let mut next_res_id: u32 = if has_materials { 2 } else { 1 };

    let _ = writeln!(rows.row()?, r#"<?xml version="1.0" encoding="UTF-8"?>"#);
    let _ = writeln!(
        rows.row()?,
        r#"<model unit="{}" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">"#,
        unit_str
    );
    let _ = writeln!(
        rows.row()?,
        r#"  <metadata name="Application">NeoBlender neoblender-export</metadata>"#
    );
    let _ = writeln!(rows.row()?, "  <resources>");

    if has_materials {
        let _ = writeln!(rows.row()?, r#"    <basematerials id="{}">"#, base_mat_res_id);
        for (idx, (mat_id, mat)) in mats_ordered.iter().enumerate() {
            mat_pindex.insert(mat_id.clone(), idx);
            let _ = writeln!(
                rows.row()?,
                r#"      <base name="{}" displaycolor="{}"/>"#,
                xml_escape(&mat.name),
                format_srgb_hex(mat)
            );
        }
        let _ = writeln!(rows.row()?, "    </basematerials>");
    }

    // Deduplicate positive-determinant object resources by (mesh_id, material_id)
    let mut shared_obj_res: HashMap<(&str, &str), u32> = HashMap::new();
    let mut build_items: Vec<(u32, Mat4)> = Vec::new();

    for (obj_id, obj) in &scene.objects {
        if !obj.visible {
            continue;
        }
        let mesh = match scene.meshes.get(&obj.mesh_id) {
            Some(m) if !m.positions.is_empty() && !m.indices.is_empty() => m,
            _ => continue,
        };

        let pose = mesh_pose(scene, frame, obj, mesh);
        let world = *pose.object_world();
        let pindex_opt = mat_pindex.get(&obj.material_id).copied();

        if pose.skinned() || world.reverses_winding() {
            // A non-rigid pose or a winding change needs its own mesh.
            let flip = world.reverses_winding();
            let res_id = next_res_id;
            next_res_id += 1;

            write_object_mesh_xml(
                rows,
                res_id,
                obj_id,
                pindex_opt.map(|p| (base_mat_res_id, p)),
                pose.vertices().map(|p| p.to_array()),
                mesh.indices.iter().copied().map(|mut tri| {
                    if flip {
                        tri.swap(1, 2);
                    }
                    tri
                }),
            )?;
            build_items.push((res_id, Mat4::IDENTITY));
        } else {
            let key = (obj.mesh_id.as_str(), obj.material_id.as_str());
            let res_id = match shared_obj_res.entry(key) {
                std::collections::hash_map::Entry::Occupied(e) => *e.get(),
                std::collections::hash_map::Entry::Vacant(e) => {
                    let id = next_res_id;
                    next_res_id += 1;
                    write_object_mesh_xml(
                        rows,
                        id,
                        &obj.mesh_id,
                        pindex_opt.map(|p| (base_mat_res_id, p)),
                        mesh.positions.iter().copied(),
                        mesh.indices.iter().copied(),
                    )?;
                    e.insert(id);
                    id
                }
            };
            build_items.push((res_id, world));
        }
    }

    rows.row()?.extend_from_slice(b"  </resources>\n  <build>\n");
    for (res_id, world) in &build_items {
        let out = rows.row()?;
        let _ = write!(out, r#"    <item objectid="{}" transform=""#, res_id);
        write_3mf_transform(out, world);
        out.extend_from_slice(b"\"/>\n");
    }
    rows.row()?.extend_from_slice(b"  </build>\n</model>\n");
    Ok(())
}

fn write_object_mesh_xml(
    rows: &mut Rows<XmlSink<'_>>,
    res_id: u32,
    name: &str,
    mat_ref: Option<(u32, usize)>,
    positions: impl Iterator<Item = [f64; 3]>,
    indices: impl Iterator<Item = [u32; 3]>,
) -> std::io::Result<()> {
    let out = rows.row()?;
    let _ = write!(
        out,
        r#"    <object id="{}" name="{}" type="model""#,
        res_id,
        xml_escape(name)
    );
    if let Some((pid, pindex)) = mat_ref {
        let _ = write!(out, r#" pid="{}" pindex="{}""#, pid, pindex);
    }
    out.extend_from_slice(b">\n      <mesh>\n        <vertices>\n");
    for p in positions {
        let out = rows.row()?;
        out.extend_from_slice(b"          <vertex x=\"");
        fixed6(out, finite(p[0]));
        out.extend_from_slice(b"\" y=\"");
        fixed6(out, finite(p[1]));
        out.extend_from_slice(b"\" z=\"");
        fixed6(out, finite(p[2]));
        out.extend_from_slice(b"\"/>\n");
    }
    rows.row()?
        .extend_from_slice(b"        </vertices>\n        <triangles>\n");
    for [a, b, c] in indices {
        let out = rows.row()?;
        let mut digits = itoa::Buffer::new();
        out.extend_from_slice(b"          <triangle v1=\"");
        out.extend_from_slice(digits.format(a).as_bytes());
        out.extend_from_slice(b"\" v2=\"");
        out.extend_from_slice(digits.format(b).as_bytes());
        out.extend_from_slice(b"\" v3=\"");
        out.extend_from_slice(digits.format(c).as_bytes());
        out.extend_from_slice(b"\"/>\n");
    }
    rows.row()?
        .extend_from_slice(b"        </triangles>\n      </mesh>\n    </object>\n");
    Ok(())
}

/// Export a NeoBlender `Scene` to a 3D-printing `.3mf` file.
pub fn export_3mf(scene: &Scene, out_path: &Path) -> Result<(), String> {
    export_3mf_at(scene, out_path, None)
}

pub(crate) fn export_3mf_at(scene: &Scene, out_path: &Path, frame: Option<&EvaluatedFrame>) -> Result<(), String> {
    let bytes = export_3mf_bytes_at(scene, frame)?;
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create directory {}: {}", parent.display(), e))?;
        }
    }
    std::fs::write(out_path, &bytes).map_err(|e| format!("Failed to write 3MF {}: {}", out_path.display(), e))
}
