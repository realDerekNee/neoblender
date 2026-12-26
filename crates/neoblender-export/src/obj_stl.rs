use crate::text_mesh::{fixed6, Rows};
use neoblender_ir::{EvaluatedFrame, Material, Scene, TriMesh, Vec3};
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as FmtWrite;
use std::io::Write as IoWrite;
use std::path::Path;

use crate::mesh_pose;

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

fn write_mtl(mats: &BTreeMap<&str, std::borrow::Cow<'_, Material>>, mtl_path: &Path) -> Result<(), String> {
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
    export_obj_at(scene, out_path, None)
}

pub(crate) fn export_obj_at(scene: &Scene, out_path: &Path, frame: Option<&EvaluatedFrame>) -> Result<(), String> {
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create directory {}: {}", parent.display(), e))?;
        }
    }

    let mut header = Vec::new();
    let _ = writeln!(header, "# NeoBlender OBJ Export");
    if let Some(stem) = out_path.file_stem().and_then(|s| s.to_str()) {
        if !stem.is_empty() {
            let mut used_mats = BTreeMap::new();
            for (id, mat) in &scene.materials {
                used_mats.insert(id.as_str(), std::borrow::Cow::Borrowed(mat));
            }
            for obj in scene
                .objects
                .values()
                .filter(|o| o.visible && !o.material_id.is_empty())
            {
                let id = obj.material_id.as_str();
                used_mats
                    .entry(id)
                    .or_insert_with(|| std::borrow::Cow::Owned(Material::preset(id)));
            }
            let mtl_filename = format!("{stem}.mtl");
            write_mtl(&used_mats, &out_path.with_file_name(&mtl_filename))?;
            let _ = writeln!(header, "mtllib {mtl_filename}");
        }
    }

    let error = |e: std::io::Error| format!("Failed to write OBJ {}: {e}", out_path.display());
    let writer = std::fs::File::create(out_path).map_err(error)?;
    write_obj_meshes(writer, scene, frame, &header).map_err(error)
}

fn write_obj_meshes(
    writer: impl std::io::Write,
    scene: &Scene,
    frame: Option<&EvaluatedFrame>,
    header: &[u8],
) -> std::io::Result<()> {
    let mut rows = Rows::new(writer);
    rows.row()?.extend_from_slice(header);
    let mut offset = 1u64;
    for (id, obj) in scene.objects.iter().filter(|(_, o)| o.visible) {
        let raw = match scene.meshes.get(&obj.mesh_id) {
            Some(m) if !m.positions.is_empty() && !m.indices.is_empty() => m,
            _ => continue,
        };

        let _ = writeln!(rows.row()?, "\no {}", sanitize_mtl_name(id));
        if !obj.material_id.is_empty() {
            let _ = writeln!(rows.row()?, "usemtl {}", sanitize_mtl_name(&obj.material_id));
        }

        // Rigid instances share their source arrays. Only bake deformed
        // geometry or fill absent attributes when necessary.
        let pose = mesh_pose(scene, frame, obj, raw);
        let prepared;
        let (mesh, transform) = if pose.skinned() {
            let mut baked = pose.baked();
            if baked.uvs.len() != baked.positions.len() {
                baked.compute_box_uvs();
            }
            prepared = baked;
            (&prepared, None)
        } else {
            let source = if raw.normals.len() == raw.positions.len() && raw.uvs.len() == raw.positions.len() {
                raw
            } else {
                let mut fixed = raw.clone();
                if fixed.normals.len() != fixed.positions.len() {
                    fixed.compute_normals(fixed.smooth_angle_deg.max(30.));
                }
                if fixed.uvs.len() != fixed.positions.len() {
                    fixed.compute_box_uvs();
                }
                prepared = fixed;
                &prepared
            };
            (source, Some(pose.object_world()))
        };

        for &p in &mesh.positions {
            let p = transform.map_or(p, |m| m.transform_point(Vec3::from_array(p)).to_array());
            vector(rows.row()?, b"v", p);
        }
        for &uv in &mesh.uvs {
            vector(rows.row()?, b"vt", uv);
        }
        let normal = transform.map(|m| m.normal_matrix());
        for &n in &mesh.normals {
            let n = normal
                .as_ref()
                .map_or(n, |m| m.transform_vector(Vec3::from_array(n)).normalized().to_array());
            vector(rows.row()?, b"vn", n);
        }
        // Every vertex now has exactly one texture coordinate and one
        // normal. Format each index once for all three OBJ slots.
        let flip = transform.is_some_and(|m| m.reverses_winding());
        for &[a, b, c] in &mesh.indices {
            let out = rows.row()?;
            out.push(b'f');
            for i in if flip { [a, c, b] } else { [a, b, c] } {
                let mut digits = itoa::Buffer::new();
                let token = digits.format(offset + i as u64).as_bytes();
                out.push(b' ');
                out.extend_from_slice(token);
                out.push(b'/');
                out.extend_from_slice(token);
                out.push(b'/');
                out.extend_from_slice(token);
            }
            out.push(b'\n');
        }
        offset += mesh.positions.len() as u64;
    }
    rows.finish()?;
    Ok(())
}

#[inline]
fn vector<const N: usize>(out: &mut Vec<u8>, prefix: &[u8], v: [f64; N]) {
    out.extend_from_slice(prefix);
    for x in v {
        out.push(b' ');
        fixed6(out, x);
    }
    out.push(b'\n');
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

fn intern_name(names: &mut Vec<String>, ids: &mut HashMap<String, u32>, value: &str) -> u32 {
    if let Some(&id) = ids.get(value) {
        return id;
    }
    let id = names.len() as u32;
    names.push(value.to_string());
    ids.insert(value.to_string(), id);
    id
}

fn parse_obj(text: &str) -> Result<ObjParse, String> {
    let mut material_ids = HashMap::new();
    let mut object_ids = HashMap::new();
    let mut face_verts: Vec<u32> = Vec::new();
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

    // Most positions use a single (texture coordinate, normal) pair.
    // Index that pair directly and hash only additional corners at seams.
    let mut first_corner: Vec<(usize, usize, u32)> = Vec::new();
    let mut seams: HashMap<(usize, usize, usize), u32> = HashMap::new();
    let mut any_missing_uv = false;
    let mut any_missing_norm = false;

    // Borrow ordinary lines. Only OBJ backslash continuations need to
    // be joined, and a face's temporary index buffer can be reused.
    let mut lines = text.lines();
    let mut continued = String::new();
    while let Some(raw) = lines.next() {
        let mut line = raw.trim_end_matches('\r');
        if line.ends_with('\\') {
            continued.clear();
            while let Some(prefix) = line.strip_suffix('\\') {
                continued.push_str(prefix);
                continued.push(' ');
                line = lines.next().unwrap_or_default().trim_end_matches('\r');
            }
            continued.push_str(line);
            line = &continued;
        }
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
                current_mat = intern_name(&mut materials, &mut material_ids, line[cmd.len()..].trim());
            }
            "mtllib" => mtllibs.push(line[cmd.len()..].trim().to_string()),
            "o" | "g" if cmd == "o" || !seen_o => {
                seen_o |= cmd == "o";
                current_obj = intern_name(&mut objects, &mut object_ids, line[cmd.len()..].trim());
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
                let n = Vec3::new(nx, ny, nz).normalized();
                raw_norm.push(if n.length_sq() > 1e-12 {
                    n.to_array()
                } else {
                    [0., 0., 1.]
                });
            }
            "f" => {
                face_verts.clear();
                first_corner.resize(raw_pos.len(), (usize::MAX, usize::MAX, u32::MAX));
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

                    let uv = vt_idx.unwrap_or(usize::MAX);
                    let normal = vn_idx.unwrap_or(usize::MAX);
                    let first = &mut first_corner[v_idx];
                    let vertex = if first.2 == u32::MAX {
                        first.0 = uv;
                        first.1 = normal;
                        &mut first.2
                    } else if (first.0, first.1) == (uv, normal) {
                        &mut first.2
                    } else {
                        seams.entry((v_idx, uv, normal)).or_insert(u32::MAX)
                    };
                    if *vertex == u32::MAX {
                        *vertex = out_pos.len() as u32;
                        out_pos.push(raw_pos[v_idx]);
                        out_uv.push(vt_idx.map(|i| raw_uv[i]).unwrap_or([0., 0.]));
                        out_norm.push(vn_idx.map(|i| raw_norm[i]).unwrap_or([0., 0., 1.]));
                    }
                    face_verts.push(*vertex);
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
        ..Default::default()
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

// With no dropped or degenerate faces the parser already emits vertices
// in first-use order, so a single material needs no second mesh.
fn compact_in_face_order(mesh: &TriMesh) -> bool {
    let mut next = 0;
    for &v in mesh.indices.iter().flatten() {
        if v > next {
            return false;
        }
        if v == next {
            next += 1;
        }
    }
    next as usize == mesh.positions.len()
}

/// Read the material libraries referenced by an OBJ relative to the
/// object file. Inspection and import use identical map and path rules.
pub fn load_obj_materials<'a>(
    path: &Path,
    libraries: impl IntoIterator<Item = &'a str>,
) -> (HashMap<String, Material>, Vec<String>) {
    let dir = path
        .parent()
        .filter(|d| !d.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut warnings = Vec::new();
    let mut defs: HashMap<String, Material> = HashMap::new();
    for lib in libraries {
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
    (defs, warnings)
}

/// Wavefront `.obj` with its `.mtl` materials: one part per `usemtl` material. MTL `Kd`, `Ns` (roughness
/// `1 - sqrt(Ns / 1000)`, Blender's rule) or PBR `Pr` / `Pm`, `d` / `Tr`, `Ke`, `Ni` and the maps `map_Kd`,
/// `map_Bump` / `bump` / `norm` (tangent-space normal map, `-bm` scale), `map_Pr`, `map_Pm`, `map_Ke`, `map_d`
/// with `-s` / `-o` / `-clamp` are mapped; OBJ UVs are v-up, so maps use `flip_y`. Faces with `vn` normals keep
/// them as authored normals. Coordinates are taken as they are (NeoBlender Z-up), like [`import_obj`].
pub fn import_obj_asset(path: &Path) -> Result<crate::ImportedAsset, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("Failed to read OBJ {}: {}", path.display(), e))?;
    let obj = parse_obj(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("mesh").to_string();
    let (defs, mut warnings) = load_obj_materials(path, obj.mtllibs.iter().map(String::as_str));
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
    // Assign compact part IDs on first use. The final slot is for
    // triangles before any usemtl statement. Reuse the ID buffer to
    // preserve both material order and the per-object triangle ranges.
    let mut by_slot = vec![None; obj.materials.len() + 1];
    let mut order = Vec::new();
    let mut sizes: Vec<usize> = Vec::new();
    let mut tri_part = obj.tri_material;
    let mut node_tris: Vec<Vec<(usize, std::ops::Range<usize>)>> = vec![Vec::new(); obj.objects.len()];
    for (t, slot) in tri_part.iter_mut().enumerate() {
        let key = (*slot as usize).min(obj.materials.len());
        let part = *by_slot[key].get_or_insert_with(|| {
            order.push(*slot);
            sizes.push(0);
            order.len() - 1
        });
        *slot = part as u32;
        let local = sizes[part];
        sizes[part] += 1;
        let Some(segs) = node_tris.get_mut(obj.tri_object[t] as usize) else {
            continue;
        };
        match segs.last_mut() {
            Some((p, r)) if *p == part && r.end == local => r.end += 1,
            _ => segs.push((part, local..local + 1)),
        }
    }
    if !order.is_empty() {
        let parts = if order.len() == 1 && compact_in_face_order(&mesh) {
            vec![std::mem::take(&mut mesh)]
        } else {
            mesh.split_by_part(&tri_part, order.len())
        };
        for (slot, mesh) in order.into_iter().zip(parts) {
            let (name, material) = match obj.materials.get(slot as usize) {
                Some(n) => (n.clone(), slot_material[slot as usize]),
                None => (stem.clone(), None),
            };
            asset.parts.push(crate::ImportedPart { name, mesh, material });
        }
    }
    asset.nodes = obj
        .objects
        .into_iter()
        .zip(node_tris)
        .map(|(name, tris)| crate::ImportedNode { name, tris })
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
    export_stl_at(scene, out_path, None)
}

pub(crate) fn export_stl_at(scene: &Scene, out_path: &Path, frame: Option<&EvaluatedFrame>) -> Result<(), String> {
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create directory {}: {}", parent.display(), e))?;
        }
    }

    let visible = || {
        scene.objects.values().filter_map(|obj| {
            let mesh = scene.meshes.get(&obj.mesh_id)?;
            (obj.visible && !mesh.positions.is_empty() && !mesh.indices.is_empty()).then_some((obj, mesh))
        })
    };
    let count = visible()
        .try_fold(0u32, |n, (_, mesh)| {
            n.checked_add(u32::try_from(mesh.indices.len()).ok()?)
        })
        .ok_or("STL exceeds the 32-bit triangle count")?;
    let error = |e: std::io::Error| format!("Failed to write STL {}: {}", out_path.display(), e);
    let mut writer = std::fs::File::create(out_path).map_err(error)?;
    let mut buffer = vec![0u8; (count as usize).min(8192) * 50];
    let mut used = 0;
    let mut header = [0u8; 84];
    let label = b"NeoBlender Binary STL";
    header[..label.len()].copy_from_slice(label);
    header[80..].copy_from_slice(&count.to_le_bytes());
    writer.write_all(&header).map_err(error)?;

    // Write records directly instead of retaining all triangles and a second
    // packed copy. Reuse transformed vertices when there is enough sharing.
    let mut vertices = Vec::new();
    for (obj, mesh) in visible() {
        let pose = mesh_pose(scene, frame, obj, mesh);
        let flip = pose.object_world().reverses_winding();
        vertices.clear();
        if mesh.positions.len() < mesh.indices.len().saturating_mul(2) {
            vertices.extend(pose.vertices());
        }
        let point = |i: u32| {
            if vertices.is_empty() {
                pose.position(i as usize)
            } else {
                vertices[i as usize]
            }
        };
        for &[ia, ib, ic] in &mesh.indices {
            if used == buffer.len() {
                writer.write_all(&buffer).map_err(error)?;
                used = 0;
            }
            let (ib, ic) = if flip { (ic, ib) } else { (ib, ic) };
            let (a, b, c) = (point(ia), point(ib), point(ic));
            let n = (b - a).cross(c - a).normalized();
            let record = &mut buffer[used..used + 50];
            for (bytes, v) in record.chunks_exact_mut(12).zip([n, a, b, c]) {
                for (dst, value) in bytes.chunks_exact_mut(4).zip(v.to_f32_array()) {
                    dst.copy_from_slice(&if value.is_finite() { value } else { 0. }.to_le_bytes());
                }
            }
            used += 50;
        }
    }
    writer.write_all(&buffer[..used]).map_err(error)?;
    writer.flush().map_err(error)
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
        ..Default::default()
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
        ..Default::default()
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
