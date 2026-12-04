use flate2::write::DeflateEncoder;
use flate2::Compression;
use hb_ir::{Mat4, Material, Scene, Units, Vec3};
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as FmtWrite;
use std::io::Write as IoWrite;
use std::path::Path;

use crate::object_world_matrix;

/// Standard IEEE 802.3 CRC-32 (reflected polynomial 0xEDB88320).
pub(crate) fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &byte in data {
        crc ^= byte as u32;
        for _ in 0..8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    !crc
}

struct ZipEntryRecord {
    name: String,
    crc32: u32,
    method: u16,
    compressed_size: u32,
    uncompressed_size: u32,
    local_header_offset: u32,
}

fn build_zip(entries: &[(&str, &[u8])]) -> Result<Vec<u8>, String> {
    let mut out: Vec<u8> = Vec::new();
    let mut records: Vec<ZipEntryRecord> = Vec::with_capacity(entries.len());

    for &(name, raw) in entries {
        let crc = crc32_ieee(raw);
        let uncompressed_size = raw.len() as u32;

        // Try raw DEFLATE (ZIP compression method 8); fall back to STORE (0) if not smaller
        let mut encoder = DeflateEncoder::new(Vec::new(), Compression::default());
        encoder
            .write_all(raw)
            .map_err(|e| format!("DEFLATE write error for {}: {}", name, e))?;
        let deflated = encoder
            .finish()
            .map_err(|e| format!("DEFLATE finish error for {}: {}", name, e))?;

        let (method, payload): (u16, &[u8]) = if deflated.len() < raw.len() {
            (8u16, &deflated)
        } else {
            (0u16, raw)
        };
        let compressed_size = payload.len() as u32;
        let local_header_offset = out.len() as u32;
        let name_bytes = name.as_bytes();

        // Local File Header (PK\x03\x04)
        out.extend_from_slice(&0x0403_4B50u32.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes()); // version needed (2.0)
        out.extend_from_slice(&0u16.to_le_bytes()); // general purpose bit flag
        out.extend_from_slice(&method.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // last mod time
        out.extend_from_slice(&0x0021u16.to_le_bytes()); // last mod date (1980-01-01)
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&compressed_size.to_le_bytes());
        out.extend_from_slice(&uncompressed_size.to_le_bytes());
        out.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // extra field length
        out.extend_from_slice(name_bytes);
        out.extend_from_slice(payload);

        records.push(ZipEntryRecord {
            name: name.to_string(),
            crc32: crc,
            method,
            compressed_size,
            uncompressed_size,
            local_header_offset,
        });
    }

    let cd_offset = out.len() as u32;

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

    let cd_size = (out.len() as u32) - cd_offset;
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

fn mat4_det3(m: &Mat4) -> f64 {
    let c0 = Vec3::new(m.cols[0][0], m.cols[0][1], m.cols[0][2]);
    let c1 = Vec3::new(m.cols[1][0], m.cols[1][1], m.cols[1][2]);
    let c2 = Vec3::new(m.cols[2][0], m.cols[2][1], m.cols[2][2]);
    c0.dot(c1.cross(c2))
}

fn format_3mf_transform(m: &Mat4) -> String {
    // 3MF row-vector affine 4x3 matrix:
    // m00 m01 m02 m10 m11 m12 m20 m21 m22 m30 m31 m32
    // In column-major Mat4, cols[0..4][0..3] maps directly to these 12 entries.
    let f = |v: f64| -> f64 {
        if v.is_finite() {
            if v.abs() < 1e-12 {
                0.0
            } else {
                v
            }
        } else {
            0.0
        }
    };
    format!(
        "{:.6} {:.6} {:.6} {:.6} {:.6} {:.6} {:.6} {:.6} {:.6} {:.6} {:.6} {:.6}",
        f(m.cols[0][0]),
        f(m.cols[0][1]),
        f(m.cols[0][2]),
        f(m.cols[1][0]),
        f(m.cols[1][1]),
        f(m.cols[1][2]),
        f(m.cols[2][0]),
        f(m.cols[2][1]),
        f(m.cols[2][2]),
        f(m.cols[3][0]),
        f(m.cols[3][1]),
        f(m.cols[3][2]),
    )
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
    let unit_str = units_to_3mf(scene.units);

    // Collect materials used by visible objects
    let mut mats_ordered: BTreeMap<String, Material> = BTreeMap::new();
    for obj in scene.objects.values() {
        if obj.visible && scene.meshes.contains_key(&obj.mesh_id) && !obj.material_id.is_empty() {
            mats_ordered
                .entry(obj.material_id.clone())
                .or_insert_with(|| {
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

    let mut model_xml = String::with_capacity(4096);
    let _ = writeln!(model_xml, r#"<?xml version="1.0" encoding="UTF-8"?>"#);
    let _ = writeln!(
        model_xml,
        r#"<model unit="{}" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">"#,
        unit_str
    );
    let _ = writeln!(
        model_xml,
        r#"  <metadata name="Application">HyperBlend hb-export</metadata>"#
    );
    let _ = writeln!(model_xml, "  <resources>");

    if has_materials {
        let _ = writeln!(model_xml, r#"    <basematerials id="{}">"#, base_mat_res_id);
        for (idx, (mat_id, mat)) in mats_ordered.iter().enumerate() {
            mat_pindex.insert(mat_id.clone(), idx);
            let _ = writeln!(
                model_xml,
                r#"      <base name="{}" displaycolor="{}"/>"#,
                xml_escape(&mat.name),
                format_srgb_hex(mat)
            );
        }
        let _ = writeln!(model_xml, "    </basematerials>");
    }

    // Deduplicate positive-determinant object resources by (mesh_id, material_id)
    let mut shared_obj_res: HashMap<(String, String), u32> = HashMap::new();
    let mut build_items: Vec<(u32, Mat4)> = Vec::new();

    for (obj_id, obj) in &scene.objects {
        if !obj.visible {
            continue;
        }
        let mesh = match scene.meshes.get(&obj.mesh_id) {
            Some(m) if !m.positions.is_empty() && !m.indices.is_empty() => m,
            _ => continue,
        };

        let world = object_world_matrix(scene, obj_id);
        let is_mirrored = mat4_det3(&world) < 0.0;
        let pindex_opt = mat_pindex.get(&obj.material_id).copied();

        if is_mirrored {
            // Bake negative-determinant transform & flipped winding into a dedicated resource
            let mut baked = mesh.clone();
            baked.transform(&world);
            let res_id = next_res_id;
            next_res_id += 1;

            write_object_mesh_xml(
                &mut model_xml,
                res_id,
                obj_id,
                pindex_opt.map(|p| (base_mat_res_id, p)),
                &baked.positions,
                &baked.indices,
            );
            build_items.push((res_id, Mat4::IDENTITY));
        } else {
            let key = (obj.mesh_id.clone(), obj.material_id.clone());
            let res_id = *shared_obj_res.entry(key).or_insert_with(|| {
                let id = next_res_id;
                next_res_id += 1;
                write_object_mesh_xml(
                    &mut model_xml,
                    id,
                    &obj.mesh_id,
                    pindex_opt.map(|p| (base_mat_res_id, p)),
                    &mesh.positions,
                    &mesh.indices,
                );
                id
            });
            build_items.push((res_id, world));
        }
    }

    let _ = writeln!(model_xml, "  </resources>");
    let _ = writeln!(model_xml, "  <build>");
    for (res_id, world) in &build_items {
        let _ = writeln!(
            model_xml,
            r#"    <item objectid="{}" transform="{}"/>"#,
            res_id,
            format_3mf_transform(world)
        );
    }
    let _ = writeln!(model_xml, "  </build>");
    let _ = writeln!(model_xml, "</model>");

    build_zip(&[
        ("[Content_Types].xml", CONTENT_TYPES_XML.as_bytes()),
        ("_rels/.rels", RELS_XML.as_bytes()),
        ("3D/3dmodel.model", model_xml.as_bytes()),
    ])
}

fn write_object_mesh_xml(
    out: &mut String,
    res_id: u32,
    name: &str,
    mat_ref: Option<(u32, usize)>,
    positions: &[[f64; 3]],
    indices: &[[u32; 3]],
) {
    if let Some((pid, pindex)) = mat_ref {
        let _ = writeln!(
            out,
            r#"    <object id="{}" name="{}" type="model" pid="{}" pindex="{}">"#,
            res_id,
            xml_escape(name),
            pid,
            pindex
        );
    } else {
        let _ = writeln!(
            out,
            r#"    <object id="{}" name="{}" type="model">"#,
            res_id,
            xml_escape(name)
        );
    }
    let _ = writeln!(out, "      <mesh>");
    let _ = writeln!(out, "        <vertices>");
    for p in positions {
        let x = if p[0].is_finite() { p[0] } else { 0.0 };
        let y = if p[1].is_finite() { p[1] } else { 0.0 };
        let z = if p[2].is_finite() { p[2] } else { 0.0 };
        let _ = writeln!(
            out,
            r#"          <vertex x="{:.6}" y="{:.6}" z="{:.6}"/>"#,
            x, y, z
        );
    }
    let _ = writeln!(out, "        </vertices>");
    let _ = writeln!(out, "        <triangles>");
    for &[a, b, c] in indices {
        let _ = writeln!(
            out,
            r#"          <triangle v1="{}" v2="{}" v3="{}"/>"#,
            a, b, c
        );
    }
    let _ = writeln!(out, "        </triangles>");
    let _ = writeln!(out, "      </mesh>");
    let _ = writeln!(out, "    </object>");
}

/// Export a HyperBlend `Scene` to a 3D-printing `.3mf` file.
pub fn export_3mf(scene: &Scene, out_path: &Path) -> Result<(), String> {
    let bytes = export_3mf_bytes(scene)?;
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create directory {}: {}", parent.display(), e))?;
        }
    }
    std::fs::write(out_path, &bytes)
        .map_err(|e| format!("Failed to write 3MF {}: {}", out_path.display(), e))
}
