use neoblender_ir::{Material, Scene, TriMesh, Vec3};
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as FmtWrite;
use std::path::Path;

use crate::object_world_matrix;

fn sanitize_mtl_name(name: &str) -> String {
    let s: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' || c == '.' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if s.is_empty() {
        "default_mat".to_string()
    } else {
        s
    }
}

fn mat4_det3(m: &neoblender_ir::Mat4) -> f64 {
    let c0 = Vec3::new(m.cols[0][0], m.cols[0][1], m.cols[0][2]);
    let c1 = Vec3::new(m.cols[1][0], m.cols[1][1], m.cols[1][2]);
    let c2 = Vec3::new(m.cols[2][0], m.cols[2][1], m.cols[2][2]);
    c0.dot(c1.cross(c2))
}

fn write_mtl(mats: &BTreeMap<String, Material>, mtl_path: &Path) -> Result<(), String> {
    let mut out = String::new();
    let _ = writeln!(out, "# NeoBlender MTL Export");
    for (id, mat) in mats {
        let mname = sanitize_mtl_name(id);
        let r = mat.base_color[0].clamp(0.0, 1.0);
        let g = mat.base_color[1].clamp(0.0, 1.0);
        let b = mat.base_color[2].clamp(0.0, 1.0);
        let rough = mat.roughness.clamp(0.0, 1.0);
        let metal = mat.metallic.clamp(0.0, 1.0);
        let ns = ((1.0 - rough).powi(2) * 1000.0).clamp(1.0, 1000.0);
        let ks_s = 0.04 + 0.96 * metal;
        let ks = [
            0.04 + (r - 0.04) * metal,
            0.04 + (g - 0.04) * metal,
            0.04 + (b - 0.04) * metal,
        ];
        let opacity = if mat.transmission > 0.0 {
            mat.alpha.min(1.0 - mat.transmission * 0.85).clamp(0.0, 1.0)
        } else {
            mat.alpha.clamp(0.0, 1.0)
        };
        let ke = [
            mat.emission[0] * mat.emission_strength,
            mat.emission[1] * mat.emission_strength,
            mat.emission[2] * mat.emission_strength,
        ];
        let illum = if opacity < 0.99 || mat.transmission > 0.0 { 4 } else { 2 };

        let _ = writeln!(out, "\nnewmtl {}", mname);
        let _ = writeln!(out, "Ka {:.6} {:.6} {:.6}", r * 0.05, g * 0.05, b * 0.05);
        let _ = writeln!(out, "Kd {:.6} {:.6} {:.6}", r, g, b);
        let _ = writeln!(
            out,
            "Ks {:.6} {:.6} {:.6}",
            ks[0].max(ks_s * 0.04),
            ks[1].max(ks_s * 0.04),
            ks[2].max(ks_s * 0.04)
        );
        let _ = writeln!(out, "Ke {:.6} {:.6} {:.6}", ke[0], ke[1], ke[2]);
        let _ = writeln!(out, "Ns {:.4}", ns);
        let _ = writeln!(out, "Ni {:.4}", mat.ior.max(1.0));
        let _ = writeln!(out, "d {:.6}", opacity);
        let _ = writeln!(out, "Pr {:.6}", rough);
        let _ = writeln!(out, "Pm {:.6}", metal);
        if mat.clearcoat > 0.0 {
            let _ = writeln!(out, "Pc {:.6}", mat.clearcoat.clamp(0.0, 1.0));
            let _ = writeln!(out, "Pcr {:.6}", mat.clearcoat_roughness.clamp(0.0, 1.0));
        }
        let _ = writeln!(out, "illum {}", illum);
    }

    std::fs::write(mtl_path, out).map_err(|e| format!("Failed to write MTL {}: {}", mtl_path.display(), e))
}

/// Export world-transformed visible objects to Wavefront `.obj` plus companion `.mtl`.
pub fn export_obj(scene: &Scene, out_path: &Path) -> Result<(), String> {
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create directory {}: {}", parent.display(), e))?;
        }
    }

    let mut used_mats: BTreeMap<String, Material> = scene.materials.clone();
    for obj in scene.objects.values() {
        if obj.visible && !obj.material_id.is_empty() && !used_mats.contains_key(&obj.material_id) {
            used_mats.insert(obj.material_id.clone(), Material::preset(&obj.material_id));
        }
    }

    let mut obj_text = String::with_capacity(4096);
    let _ = writeln!(obj_text, "# NeoBlender OBJ Export");

    if let Some(stem) = out_path.file_stem().and_then(|s| s.to_str()) {
        if !stem.is_empty() {
            let mtl_filename = format!("{}.mtl", stem);
            let mtl_path = out_path.with_file_name(&mtl_filename);
            write_mtl(&used_mats, &mtl_path)?;
            let _ = writeln!(obj_text, "mtllib {}", mtl_filename);
        }
    }

    let mut v_offset: u32 = 1;
    let mut vt_offset: u32 = 1;
    let mut vn_offset: u32 = 1;

    for (id, obj) in &scene.objects {
        if !obj.visible {
            continue;
        }
        let raw_mesh = match scene.meshes.get(&obj.mesh_id) {
            Some(m) if !m.positions.is_empty() && !m.indices.is_empty() => m,
            _ => continue,
        };

        let world = object_world_matrix(scene, id);
        let mut mesh = raw_mesh.clone();
        if mesh.normals.len() != mesh.positions.len() {
            mesh.compute_normals(mesh.smooth_angle_deg.max(30.0));
        }
        if mesh.uvs.len() != mesh.positions.len() {
            mesh.compute_box_uvs();
        }
        mesh.transform(&world);

        let _ = writeln!(obj_text, "\no {}", sanitize_mtl_name(id));
        if !obj.material_id.is_empty() {
            let _ = writeln!(obj_text, "usemtl {}", sanitize_mtl_name(&obj.material_id));
        }

        for p in &mesh.positions {
            let _ = writeln!(obj_text, "v {:.6} {:.6} {:.6}", p[0], p[1], p[2]);
        }
        for uv in &mesh.uvs {
            let _ = writeln!(obj_text, "vt {:.6} {:.6}", uv[0], uv[1]);
        }
        for n in &mesh.normals {
            let _ = writeln!(obj_text, "vn {:.6} {:.6} {:.6}", n[0], n[1], n[2]);
        }
        for &[a, b, c] in &mesh.indices {
            let va = v_offset + a;
            let vb = v_offset + b;
            let vc = v_offset + c;
            let ta = vt_offset + a;
            let tb = vt_offset + b;
            let tc = vt_offset + c;
            let na = vn_offset + a;
            let nb = vn_offset + b;
            let nc = vn_offset + c;
            let _ = writeln!(
                obj_text,
                "f {}/{}/{} {}/{}/{} {}/{}/{}",
                va, ta, na, vb, tb, nb, vc, tc, nc
            );
        }

        let n_verts = mesh.positions.len() as u32;
        v_offset += n_verts;
        vt_offset += mesh.uvs.len() as u32;
        vn_offset += mesh.normals.len() as u32;
    }

    std::fs::write(out_path, obj_text).map_err(|e| format!("Failed to write OBJ {}: {}", out_path.display(), e))
}

fn resolve_obj_index(raw: isize, len: usize) -> Result<usize, String> {
    if raw > 0 {
        let idx = (raw - 1) as usize;
        if idx < len {
            Ok(idx)
        } else {
            Err(format!("OBJ index {} out of bounds (len={})", raw, len))
        }
    } else if raw < 0 {
        let resolved = len as isize + raw;
        if resolved >= 0 && (resolved as usize) < len {
            Ok(resolved as usize)
        } else {
            Err(format!("OBJ negative index {} out of bounds (len={})", raw, len))
        }
    } else {
        Err("OBJ index 0 is invalid (1-based indexing)".to_string())
    }
}

/// Pure-Rust Wavefront `.obj` importer supporting negative indices, n-gon fan triangulation, and `v/vt/vn` variants.
pub fn import_obj(path: &Path) -> Result<TriMesh, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("Failed to read OBJ {}: {}", path.display(), e))?;
    import_obj_str(&text)
}

/// Parse Wavefront `.obj` text directly into a `TriMesh`.
pub fn import_obj_str(text: &str) -> Result<TriMesh, String> {
    Ok(parse_obj(text)?.mesh)
}

/// An OBJ with its `usemtl` assignment per triangle (index into `materials`, `u32::MAX` = none) and `mtllib`s.
struct ObjParse {
    mesh: TriMesh,
    /// Every face had `vn` normals (kept as authored normals by the asset import).
    authored_normals: bool,
    tri_material: Vec<u32>,
    materials: Vec<String>,
    mtllibs: Vec<String>,
    /// Object (`o`, else `g` while no `o` was seen) of every triangle: index into `objects`, `u32::MAX` = none.
    tri_object: Vec<u32>,
    objects: Vec<String>,
}

fn parse_obj(text: &str) -> Result<ObjParse, String> {
    let mut current_mat = u32::MAX;
    let mut materials: Vec<String> = Vec::new();
    let mut mtllibs: Vec<String> = Vec::new();
    let mut tri_material: Vec<u32> = Vec::new();
    let (mut current_obj, mut objects, mut tri_object, mut seen_o) =
        (u32::MAX, Vec::<String>::new(), Vec::new(), false);
    let mut raw_pos: Vec<[f64; 3]> = Vec::new();
    let mut raw_uv: Vec<[f64; 2]> = Vec::new();
    let mut raw_norm: Vec<[f64; 3]> = Vec::new();

    let mut out_pos: Vec<[f64; 3]> = Vec::new();
    let mut out_uv: Vec<[f64; 2]> = Vec::new();
    let mut out_norm: Vec<[f64; 3]> = Vec::new();
    let mut out_indices: Vec<[u32; 3]> = Vec::new();

    let mut vert_map: HashMap<(usize, Option<usize>, Option<usize>), u32> = HashMap::new();
    let mut any_missing_uv = false;
    let mut any_missing_norm = false;

    // Join backslash line continuations
    let mut logical_lines: Vec<String> = Vec::new();
    let mut current = String::new();
    for raw_line in text.lines() {
        let trimmed = raw_line.trim_end_matches('\r');
        if let Some(prefix) = trimmed.strip_suffix('\\') {
            current.push_str(prefix);
            current.push(' ');
        } else if !current.is_empty() {
            current.push_str(trimmed);
            logical_lines.push(std::mem::take(&mut current));
        } else {
            logical_lines.push(trimmed.to_string());
        }
    }
    if !current.is_empty() {
        logical_lines.push(current);
    }

    for line in &logical_lines {
        let line = match line.split('#').next() {
            Some(s) => s.trim(),
            None => continue,
        };
        if line.is_empty() {
            continue;
        }
        let mut parts = line.split_whitespace();
        let cmd = match parts.next() {
            Some(c) => c,
            None => continue,
        };

        match cmd {
            "usemtl" => {
                let name = line[cmd.len()..].trim().to_string();
                current_mat = match materials.iter().position(|m| *m == name) {
                    Some(i) => i as u32,
                    None => {
                        materials.push(name);
                        (materials.len() - 1) as u32
                    }
                };
            }
            "mtllib" => mtllibs.push(line[cmd.len()..].trim().to_string()),
            "o" | "g" if cmd == "o" || !seen_o => {
                seen_o |= cmd == "o";
                let name = line[cmd.len()..].trim().to_string();
                current_obj = match objects.iter().position(|o| *o == name) {
                    Some(i) => i as u32,
                    None => {
                        objects.push(name);
                        (objects.len() - 1) as u32
                    }
                };
            }
            "v" => {
                let x: f64 = parts
                    .next()
                    .ok_or_else(|| "OBJ 'v' missing x".to_string())?
                    .parse()
                    .map_err(|e| format!("Invalid OBJ 'v' x: {}", e))?;
                let y: f64 = parts
                    .next()
                    .ok_or_else(|| "OBJ 'v' missing y".to_string())?
                    .parse()
                    .map_err(|e| format!("Invalid OBJ 'v' y: {}", e))?;
                let z: f64 = parts
                    .next()
                    .ok_or_else(|| "OBJ 'v' missing z".to_string())?
                    .parse()
                    .map_err(|e| format!("Invalid OBJ 'v' z: {}", e))?;
                raw_pos.push([x, y, z]);
            }
            "vt" => {
                let u: f64 = parts
                    .next()
                    .ok_or_else(|| "OBJ 'vt' missing u".to_string())?
                    .parse()
                    .map_err(|e| format!("Invalid OBJ 'vt' u: {}", e))?;
                let v: f64 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                raw_uv.push([u, v]);
            }
            "vn" => {
                let nx: f64 = parts
                    .next()
                    .ok_or_else(|| "OBJ 'vn' missing x".to_string())?
                    .parse()
                    .map_err(|e| format!("Invalid OBJ 'vn' x: {}", e))?;
                let ny: f64 = parts
                    .next()
                    .ok_or_else(|| "OBJ 'vn' missing y".to_string())?
                    .parse()
                    .map_err(|e| format!("Invalid OBJ 'vn' y: {}", e))?;
                let nz: f64 = parts
                    .next()
                    .ok_or_else(|| "OBJ 'vn' missing z".to_string())?
                    .parse()
                    .map_err(|e| format!("Invalid OBJ 'vn' z: {}", e))?;
                raw_norm.push([nx, ny, nz]);
            }
            "f" => {
                let mut face_verts: Vec<u32> = Vec::new();
                for tok in parts {
                    let mut segs = tok.split('/');
                    let v_str = segs.next().ok_or_else(|| format!("Empty OBJ face token: {}", tok))?;
                    let v_raw: isize = v_str
                        .parse()
                        .map_err(|e| format!("Invalid OBJ vertex index '{}': {}", v_str, e))?;
                    let v_idx = resolve_obj_index(v_raw, raw_pos.len())?;

                    let vt_idx = match segs.next() {
                        Some(s) if !s.is_empty() => {
                            let r: isize = s
                                .parse()
                                .map_err(|e| format!("Invalid OBJ texcoord index '{}': {}", s, e))?;
                            Some(resolve_obj_index(r, raw_uv.len())?)
                        }
                        _ => None,
                    };

                    let vn_idx = match segs.next() {
                        Some(s) if !s.is_empty() => {
                            let r: isize = s
                                .parse()
                                .map_err(|e| format!("Invalid OBJ normal index '{}': {}", s, e))?;
                            Some(resolve_obj_index(r, raw_norm.len())?)
                        }
                        _ => None,
                    };

                    if vt_idx.is_none() {
                        any_missing_uv = true;
                    }
                    if vn_idx.is_none() {
                        any_missing_norm = true;
                    }

                    let key = (v_idx, vt_idx, vn_idx);
                    let mapped = *vert_map.entry(key).or_insert_with(|| {
                        let id = out_pos.len() as u32;
                        out_pos.push(raw_pos[v_idx]);
                        out_uv.push(vt_idx.map(|i| raw_uv[i]).unwrap_or([0.0, 0.0]));
                        out_norm.push(
                            vn_idx
                                .map(|i| {
                                    let n = Vec3::from_array(raw_norm[i]).normalized();
                                    if n.length_sq() > 1e-12 {
                                        n.to_array()
                                    } else {
                                        [0.0, 0.0, 1.0]
                                    }
                                })
                                .unwrap_or([0.0, 0.0, 1.0]),
                        );
                        id
                    });
                    face_verts.push(mapped);
                }

                // Fan triangulation for triangles, quads, and arbitrary n-gons
                if face_verts.len() >= 3 {
                    let v0 = face_verts[0];
                    for i in 1..(face_verts.len() - 1) {
                        let v1 = face_verts[i];
                        let v2 = face_verts[i + 1];
                        if v0 != v1 && v1 != v2 && v2 != v0 {
                            out_indices.push([v0, v1, v2]);
                            tri_material.push(current_mat);
                            tri_object.push(current_obj);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    let mut mesh = TriMesh {
        positions: out_pos,
        normals: if any_missing_norm { Vec::new() } else { out_norm },
        uvs: if any_missing_uv { Vec::new() } else { out_uv },
        indices: out_indices,
        skin_joints: Vec::new(),
        skin_weights: Vec::new(),
        extra_uvs: Vec::new(),
        smooth_angle_deg: 35.0,
        source_normals: false,
    };

    let authored_normals = !any_missing_norm && !mesh.positions.is_empty();
    if mesh.normals.len() != mesh.positions.len() {
        mesh.compute_normals(35.0);
    }
    if mesh.uvs.len() != mesh.positions.len() {
        mesh.compute_box_uvs();
    }

    Ok(ObjParse {
        mesh,
        authored_normals,
        tri_material,
        materials,
        mtllibs,
        tri_object,
        objects,
    })
}

/// Wavefront `.obj` with its `.mtl` materials: one part per `usemtl` material. MTL `Kd`, `Ns` (roughness
/// `1 - sqrt(Ns / 1000)`, Blender's rule) or PBR `Pr` / `Pm`, `d` / `Tr`, `Ke`, `Ni` and the maps `map_Kd`,
/// `map_Bump` / `bump` / `norm` (tangent-space normal map, `-bm` scale), `map_Pr`, `map_Pm`, `map_Ke`, `map_d`
/// with `-s` / `-o` / `-clamp` are mapped; OBJ UVs are v-up, so maps use `flip_y`. Faces with `vn` normals keep
/// them as authored normals. Coordinates are taken as they are (NeoBlender Z-up), like [`import_obj`].
pub fn import_obj_asset(path: &Path) -> Result<crate::ImportedAsset, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("Failed to read OBJ {}: {}", path.display(), e))?;
    let obj = parse_obj(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    let dir = path
        .parent()
        .filter(|d| !d.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("mesh").to_string();
    let mut warnings = Vec::new();
    let mut defs: HashMap<String, Material> = HashMap::new();
    for lib in &obj.mtllibs {
        let res = crate::gltf_import::resolve_relative(dir, lib)
            .and_then(|p| std::fs::read_to_string(&p).map_err(|e| e.to_string()).map(|t| (p, t)));
        match res {
            Ok((p, t)) => {
                let base = p
                    .parent()
                    .filter(|d| !d.as_os_str().is_empty())
                    .unwrap_or(Path::new("."));
                parse_mtl(&t, base, &mut defs, &mut warnings);
            }
            Err(e) => warnings.push(format!("mtllib '{lib}': {e}; its materials are not imported")),
        }
    }
    let mut mesh = obj.mesh;
    if obj.authored_normals {
        mesh.source_normals = true;
        mesh.smooth_angle_deg = 180.0;
    }
    let mut asset = crate::ImportedAsset::default();
    let mut slot_material: Vec<Option<usize>> = Vec::new();
    for name in &obj.materials {
        slot_material.push(match defs.get(name) {
            Some(m) => {
                asset.materials.push(m.clone());
                Some(asset.materials.len() - 1)
            }
            None => {
                warnings.push(format!(
                    "usemtl '{name}' is not defined in the .mtl files; default material used"
                ));
                None
            }
        });
    }
    // One part per material slot (first use order), plus faces without usemtl.
    let mut order: Vec<u32> = Vec::new();
    for &m in &obj.tri_material {
        if !order.contains(&m) {
            order.push(m);
        }
    }
    let nv = mesh.positions.len();
    for &slot in &order {
        let mut remap: HashMap<u32, u32> = HashMap::new();
        let mut part = TriMesh {
            smooth_angle_deg: mesh.smooth_angle_deg,
            source_normals: mesh.source_normals,
            ..TriMesh::default()
        };
        for (t, tri) in mesh.indices.iter().enumerate() {
            if obj.tri_material[t] != slot {
                continue;
            }
            let mut nt = [0u32; 3];
            for (k, &v) in tri.iter().enumerate() {
                nt[k] = *remap.entry(v).or_insert_with(|| {
                    let vi = v as usize;
                    part.positions.push(mesh.positions[vi]);
                    if mesh.normals.len() == nv {
                        part.normals.push(mesh.normals[vi]);
                    }
                    if mesh.uvs.len() == nv {
                        part.uvs.push(mesh.uvs[vi]);
                    }
                    (part.positions.len() - 1) as u32
                });
            }
            part.indices.push(nt);
        }
        let (name, material) = match obj.materials.get(slot as usize) {
            Some(n) => (n.clone(), slot_material[slot as usize]),
            None => (stem.clone(), None),
        };
        asset.parts.push(crate::ImportedPart {
            name,
            mesh: part,
            material,
        });
    }
    // Objects: each triangle's part is its material slot's (parts follow `order`), in file order within it.
    let part_of_slot: HashMap<u32, usize> = order.iter().enumerate().map(|(i, &s)| (s, i)).collect();
    let mut filled = vec![0usize; asset.parts.len()];
    let mut node_tris: Vec<Vec<(usize, std::ops::Range<usize>)>> = vec![Vec::new(); obj.objects.len()];
    for (t, &slot) in obj.tri_material.iter().enumerate() {
        let part = part_of_slot[&slot];
        let local = filled[part];
        filled[part] += 1;
        let Some(segs) = node_tris.get_mut(obj.tri_object[t] as usize) else {
            continue;
        };
        match segs.last_mut() {
            Some((p, r)) if *p == part && r.end == local => r.end += 1,
            _ => segs.push((part, local..local + 1)),
        }
    }
    asset.nodes = obj
        .objects
        .iter()
        .zip(node_tris)
        .map(|(name, tris)| crate::ImportedNode {
            name: name.clone(),
            tris,
        })
        .collect();
    if asset.parts.is_empty() {
        mesh.source_normals = false;
        asset.parts.push(crate::ImportedPart {
            name: stem,
            mesh: std::mem::take(&mut mesh),
            material: None,
        });
    }
    asset.warnings = warnings;
    Ok(asset)
}

/// MTL statements into `defs` (see [`import_obj_asset`]); unsupported maps / statements become warnings.
fn parse_mtl(text: &str, dir: &Path, defs: &mut HashMap<String, Material>, warnings: &mut Vec<String>) {
    let mut cur: Option<(String, Material, MtlExtra)> = None;
    #[derive(Default)]
    struct MtlExtra {
        ns: Option<f32>,
        pr: Option<f32>,
        pm: Option<f32>,
        ke: Option<[f32; 3]>,
        maps: neoblender_ir::MaterialMaps,
        any_map: bool,
    }
    fn finish(cur: Option<(String, Material, MtlExtra)>, defs: &mut HashMap<String, Material>) {
        let Some((name, mut m, x)) = cur else { return };
        m.roughness = match (x.pr, x.ns) {
            (Some(r), _) => r.clamp(0.0, 1.0),
            (None, Some(ns)) => 1.0 - (ns.clamp(0.0, 1000.0) / 1000.0).sqrt(),
            _ if x.maps.roughness.is_some() => 1.0,
            _ => 0.5,
        };
        // Factors multiply textures. An omitted Pm must not zero a metal
        // map, while an explicit Pm of zero remains meaningful.
        m.metallic = x.pm.unwrap_or(if x.maps.metallic.is_some() { 1. } else { 0. });
        if let Some(ke) = x.ke {
            m.emission = ke;
            m.emission_strength = if ke.iter().any(|&c| c > 0.0) { 1.0 } else { 0.0 };
        }
        if x.any_map {
            m.maps = Some(x.maps);
        }
        defs.insert(name, m);
    }
    let floats = |rest: &str| -> Vec<f32> { rest.split_whitespace().filter_map(|t| t.parse().ok()).collect() };
    for raw in text.lines() {
        let line = raw.split('#').next().unwrap_or("").trim();
        let (key, rest) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
        let rest = rest.trim();
        if key.is_empty() {
            continue;
        }
        if key == "newmtl" {
            finish(cur.take(), defs);
            let mut m = Material::preset("studio_clay");
            m.name = rest.to_string();
            m.base_color = [0.8, 0.8, 0.8];
            m.ior = 1.5;
            m.clearcoat = 0.0;
            cur = Some((rest.to_string(), m, MtlExtra::default()));
            continue;
        }
        let Some((mname, m, x)) = cur.as_mut() else { continue };
        let f = floats(rest);
        match key {
            "Kd" if f.len() >= 3 => m.base_color = [f[0], f[1], f[2]],
            "Ns" if !f.is_empty() => x.ns = Some(f[0]),
            "Pr" if !f.is_empty() => x.pr = Some(f[0]),
            "Pm" if !f.is_empty() => x.pm = Some(f[0].clamp(0.0, 1.0)),
            "d" if !f.is_empty() => m.alpha = f[0].clamp(0.0, 1.0),
            "Tr" if !f.is_empty() => m.alpha = (1.0 - f[0]).clamp(0.0, 1.0),
            "Ke" if f.len() >= 3 => x.ke = Some([f[0], f[1], f[2]]),
            "Ni" if !f.is_empty() && f[0] >= 1.0 => m.ior = f[0],
            "Ka" | "Ks" | "illum" | "Tf" | "Pc" | "Pcr" | "Ps" | "aniso" | "anisor" => {}
            "map_Kd" | "map_Bump" | "map_bump" | "bump" | "norm" | "map_Pr" | "map_Pm" | "map_Ke" | "map_d" => {
                let (file, opts) = mtl_map_args(rest);
                // Windows-authored MTL files often use backslashes.
                let file = file.replace('\\', "/");
                let res =
                    crate::gltf_import::resolve_relative(dir, &file).and_then(crate::gltf_import::checked_image_path);
                let path = match res {
                    Ok(p) => p.to_string_lossy().into_owned(),
                    Err(e) => {
                        warnings.push(format!(
                            "material '{mname}' {key}: image '{file}' {e}; the material factors are used instead"
                        ));
                        continue;
                    }
                };
                let srgb = matches!(key, "map_Kd" | "map_Ke");
                let map = neoblender_ir::ImageMap {
                    path,
                    transform: [opts.s[0], 0.0, 0.0, 0.0, opts.s[1], 0.0, opts.o[0], opts.o[1], 1.0],
                    wrap_s: if opts.clamp { 1001 } else { 1000 },
                    wrap_t: if opts.clamp { 1001 } else { 1000 },
                    flip_y: true,
                    srgb,
                    channel: 0,
                    uv_set: 0,
                    nearest: false,
                };
                let mp = &mut x.maps;
                match key {
                    "map_Kd" => mp.base_color = Some(map),
                    "map_Pr" => mp.roughness = Some(map),
                    "map_Pm" => mp.metallic = Some(map),
                    "map_Ke" => {
                        mp.emissive = Some(map);
                        if x.ke.is_none_or(|k| k.iter().all(|&c| c == 0.0)) {
                            x.ke = Some([1.0; 3]);
                        }
                    }
                    "map_d" => {
                        mp.alpha = Some(map);
                        mp.transparent = true;
                    }
                    _ => {
                        // OBJ v points up the image, so +green follows +dP/dv: no sign flip (unlike glTF).
                        mp.normal = Some(map);
                        mp.normal_scale = [opts.bm, opts.bm];
                    }
                }
                x.any_map = true;
            }
            other => warnings.push(format!("material '{mname}': MTL statement '{other}' not imported")),
        }
    }
    finish(cur, defs);
}

struct MtlMapOpts {
    s: [f32; 2],
    o: [f32; 2],
    bm: f32,
    clamp: bool,
}

/// `[-opt args...] file name with spaces` -> (file, options).
fn mtl_map_args(rest: &str) -> (String, MtlMapOpts) {
    let mut o = MtlMapOpts {
        s: [1.0, 1.0],
        o: [0.0, 0.0],
        bm: 1.0,
        clamp: false,
    };
    let toks: Vec<&str> = rest.split_whitespace().collect();
    let mut i = 0;
    let num = |t: &str| t.parse::<f32>().ok();
    while i < toks.len() && toks[i].starts_with('-') {
        let opt = toks[i];
        i += 1;
        let mut vals = Vec::new();
        let max = match opt {
            "-o" | "-s" | "-t" => 3,
            "-mm" => 2,
            "-clamp" | "-blendu" | "-blendv" | "-cc" | "-imfchan" | "-type" => {
                if let Some(v) = toks.get(i) {
                    if opt == "-clamp" {
                        o.clamp = *v == "on";
                    }
                    i += 1;
                }
                continue;
            }
            _ => 1,
        };
        while vals.len() < max && i < toks.len() {
            match num(toks[i]) {
                Some(v) => {
                    vals.push(v);
                    i += 1;
                }
                None => break,
            }
        }
        match opt {
            "-s" if vals.len() >= 2 => o.s = [vals[0], vals[1]],
            "-o" if vals.len() >= 2 => o.o = [vals[0], vals[1]],
            "-bm" if !vals.is_empty() => o.bm = vals[0],
            _ => {}
        }
    }
    (toks[i.min(toks.len())..].join(" "), o)
}

// ============================================================================
// Binary & ASCII STL Exporter / Importer
// ============================================================================

/// Export visible scene geometry to Binary `.stl` with exact geometric face normals.
pub fn export_stl(scene: &Scene, out_path: &Path) -> Result<(), String> {
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create directory {}: {}", parent.display(), e))?;
        }
    }

    // Collect all world-space triangles first so we know exact triangle count
    let mut tris: Vec<([f32; 3], [f32; 3], [f32; 3], [f32; 3])> = Vec::new();

    for (id, obj) in &scene.objects {
        if !obj.visible {
            continue;
        }
        let mesh = match scene.meshes.get(&obj.mesh_id) {
            Some(m) if !m.positions.is_empty() && !m.indices.is_empty() => m,
            _ => continue,
        };

        let world = object_world_matrix(scene, id);
        let flip = mat4_det3(&world) < 0.0;

        for &[ia, ib, ic] in &mesh.indices {
            let (i1, i2) = if flip { (ic, ib) } else { (ib, ic) };
            let a = world.transform_point(Vec3::from_array(mesh.positions[ia as usize]));
            let b = world.transform_point(Vec3::from_array(mesh.positions[i1 as usize]));
            let c = world.transform_point(Vec3::from_array(mesh.positions[i2 as usize]));
            let n = (b - a).cross(c - a).normalized();
            tris.push((n.to_f32_array(), a.to_f32_array(), b.to_f32_array(), c.to_f32_array()));
        }
    }

    let mut bytes = Vec::with_capacity(84 + tris.len() * 50);
    // 80-byte binary STL header (must not start with "solid ")
    let mut header = [0u8; 80];
    let label = b"NeoBlender Binary STL";
    header[..label.len()].copy_from_slice(label);
    bytes.extend_from_slice(&header);
    bytes.extend_from_slice(&(tris.len() as u32).to_le_bytes());

    for (n, a, b, c) in tris {
        for v in [n, a, b, c] {
            for comp in v {
                let s = if comp.is_finite() { comp } else { 0.0 };
                bytes.extend_from_slice(&s.to_le_bytes());
            }
        }
        bytes.extend_from_slice(&0u16.to_le_bytes());
    }

    std::fs::write(out_path, &bytes).map_err(|e| format!("Failed to write STL {}: {}", out_path.display(), e))
}

fn parse_ascii_stl(text: &str) -> Result<TriMesh, String> {
    let mut positions: Vec<[f64; 3]> = Vec::new();
    let mut indices: Vec<[u32; 3]> = Vec::new();
    let mut loop_verts: Vec<u32> = Vec::new();
    let mut in_loop = false;
    let mut saw_solid = false;

    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let lower = line.to_ascii_lowercase();
        if lower.starts_with("solid") {
            saw_solid = true;
        } else if lower.starts_with("outer loop") {
            in_loop = true;
            loop_verts.clear();
        } else if lower.starts_with("vertex") {
            let mut parts = line.split_whitespace();
            let _ = parts.next(); // "vertex"
            let x: f64 = parts
                .next()
                .ok_or_else(|| "ASCII STL vertex missing x".to_string())?
                .parse()
                .map_err(|e| format!("Invalid ASCII STL x: {}", e))?;
            let y: f64 = parts
                .next()
                .ok_or_else(|| "ASCII STL vertex missing y".to_string())?
                .parse()
                .map_err(|e| format!("Invalid ASCII STL y: {}", e))?;
            let z: f64 = parts
                .next()
                .ok_or_else(|| "ASCII STL vertex missing z".to_string())?
                .parse()
                .map_err(|e| format!("Invalid ASCII STL z: {}", e))?;
            let idx = positions.len() as u32;
            positions.push([x, y, z]);
            if in_loop {
                loop_verts.push(idx);
            } else {
                // Handle slightly non-standard ASCII STL without explicit outer loop
                loop_verts.push(idx);
                if loop_verts.len() == 3 {
                    indices.push([loop_verts[0], loop_verts[1], loop_verts[2]]);
                    loop_verts.clear();
                }
            }
        } else if lower.starts_with("endloop") {
            if loop_verts.len() >= 3 {
                let v0 = loop_verts[0];
                for i in 1..(loop_verts.len() - 1) {
                    indices.push([v0, loop_verts[i], loop_verts[i + 1]]);
                }
            }
            loop_verts.clear();
            in_loop = false;
        }
    }

    if !saw_solid && indices.is_empty() {
        return Err("Invalid ASCII STL: missing 'solid' header".to_string());
    }

    let mut mesh = TriMesh {
        positions,
        normals: Vec::new(),
        uvs: Vec::new(),
        indices,
        skin_joints: Vec::new(),
        skin_weights: Vec::new(),
        extra_uvs: Vec::new(),
        smooth_angle_deg: 35.0,
        source_normals: false,
    };
    if !mesh.positions.is_empty() {
        let eps = (mesh.aabb().diagonal() * 1e-6).max(1e-6);
        mesh.weld(eps);
    }
    Ok(mesh)
}

fn parse_binary_stl(bytes: &[u8]) -> Result<TriMesh, String> {
    if bytes.len() < 84 {
        return Err("Binary STL file too short (< 84 bytes)".to_string());
    }
    let tri_count = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize;
    let required = 84usize
        .checked_add(
            tri_count
                .checked_mul(50)
                .ok_or_else(|| "Binary STL triangle count overflow".to_string())?,
        )
        .ok_or_else(|| "Binary STL size overflow".to_string())?;
    if bytes.len() < required {
        return Err(format!(
            "Binary STL truncated: expected {} bytes for {} triangles, got {}",
            required,
            tri_count,
            bytes.len()
        ));
    }

    let mut positions = Vec::with_capacity(tri_count * 3);
    let mut indices = Vec::with_capacity(tri_count);

    let read_f32 =
        |off: usize| -> f64 { f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]) as f64 };

    for t in 0..tri_count {
        let base = 84 + t * 50;
        // Skip 12-byte normal at base..base+12
        let v0 = [read_f32(base + 12), read_f32(base + 16), read_f32(base + 20)];
        let v1 = [read_f32(base + 24), read_f32(base + 28), read_f32(base + 32)];
        let v2 = [read_f32(base + 36), read_f32(base + 40), read_f32(base + 44)];
        let idx = positions.len() as u32;
        positions.push(v0);
        positions.push(v1);
        positions.push(v2);
        indices.push([idx, idx + 1, idx + 2]);
    }

    let mut mesh = TriMesh {
        positions,
        normals: Vec::new(),
        uvs: Vec::new(),
        indices,
        skin_joints: Vec::new(),
        skin_weights: Vec::new(),
        extra_uvs: Vec::new(),
        smooth_angle_deg: 35.0,
        source_normals: false,
    };
    if !mesh.positions.is_empty() {
        let eps = (mesh.aabb().diagonal() * 1e-6).max(1e-6);
        mesh.weld(eps);
    }
    Ok(mesh)
}

/// Auto-detect ASCII vs Binary `.stl` and import into a cleanly welded `TriMesh`.
pub fn import_stl(path: &Path) -> Result<TriMesh, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("Failed to read STL {}: {}", path.display(), e))?;
    import_stl_bytes(&bytes)
}

/// Auto-detect ASCII vs Binary `.stl` from raw bytes and import into a cleanly welded `TriMesh`.
pub fn import_stl_bytes(bytes: &[u8]) -> Result<TriMesh, String> {
    let exact_binary_size = if bytes.len() >= 84 {
        let tri_count = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize;
        84usize
            .checked_add(tri_count.saturating_mul(50))
            .map(|expected| expected == bytes.len())
            .unwrap_or(false)
    } else {
        false
    };

    if let Ok(text) = std::str::from_utf8(bytes) {
        let trimmed = text.trim_start();
        let lower_head = trimmed.get(..trimmed.len().min(64)).unwrap_or("").to_ascii_lowercase();
        if lower_head.starts_with("solid") {
            let lower_all = trimmed.to_ascii_lowercase();
            let looks_like_ascii =
                (lower_all.contains("facet") && lower_all.contains("vertex")) || lower_all.contains("endsolid");
            if looks_like_ascii && (!exact_binary_size || parse_ascii_stl(text).is_ok()) {
                return parse_ascii_stl(text);
            }
        }
    }

    if bytes.len() >= 84 {
        parse_binary_stl(bytes)
    } else {
        Err("Unrecognized STL format (neither valid ASCII nor >=84-byte binary STL)".to_string())
    }
}
