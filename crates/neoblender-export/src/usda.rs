mod camera;
mod geometry;

use crate::text_mesh::Rows;

use neoblender_ir::{AnimChannel, AnimTrack, Easing, LightKind, Material, Scene, Vec3};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::{self, Write};
use std::path::Path;

fn sanitize_usd_ident(raw: &str, used: &mut HashSet<String>) -> String {
    let mut base = String::with_capacity(raw.len() + 1);
    for (i, c) in raw.chars().enumerate() {
        if i == 0 {
            if c.is_ascii_alphabetic() || c == '_' {
                base.push(c);
            } else if c.is_ascii_digit() {
                base.push('_');
                base.push(c);
            } else {
                base.push('_');
            }
        } else if c.is_ascii_alphanumeric() || c == '_' {
            base.push(c);
        } else {
            base.push('_');
        }
    }
    if base.is_empty() {
        base.push_str("_prim");
    }
    if used.insert(base.clone()) {
        return base;
    }
    let mut n = 1usize;
    loop {
        let candidate = format!("{}_{}", base, n);
        if used.insert(candidate.clone()) {
            return candidate;
        }
        n += 1;
    }
}

#[inline]
fn clean_f64(v: f64) -> f64 {
    if v.is_finite() {
        if v.abs() < 1e-12 {
            0.0
        } else {
            v
        }
    } else {
        0.0
    }
}

#[inline]
fn clean_f32(v: f32) -> f32 {
    if v.is_finite() {
        if v.abs() < 1e-9 {
            0.0
        } else {
            v
        }
    } else {
        0.0
    }
}

fn fmt_num(v: f64) -> String {
    let mut buf = Vec::with_capacity(16);
    geometry::number(&mut buf, v);
    String::from_utf8(buf).expect("decimal digits are ASCII")
}

fn fmt_vec3(v: [f64; 3]) -> String {
    format!("({}, {}, {})", fmt_num(v[0]), fmt_num(v[1]), fmt_num(v[2]))
}

fn fmt_vec3_f32(v: [f32; 3]) -> String {
    format!(
        "({}, {}, {})",
        fmt_num(clean_f32(v[0]) as f64),
        fmt_num(clean_f32(v[1]) as f64),
        fmt_num(clean_f32(v[2]) as f64)
    )
}

/// USD has always coalesced near-duplicate object keys, keeping the
/// last one. Ordinary ordered tracks can stay borrowed from the scene.
fn ordered_keys(track: &AnimTrack) -> std::borrow::Cow<'_, AnimTrack> {
    if track.keyframes.windows(2).all(|w| w[1].frame - w[0].frame >= 1e-6) {
        return std::borrow::Cow::Borrowed(track);
    }
    let mut sorted = track.clone();
    sorted
        .keyframes
        .sort_by(|a, b| a.frame.partial_cmp(&b.frame).unwrap_or(std::cmp::Ordering::Equal));
    sorted.keyframes.dedup_by(|later, earlier| {
        if (later.frame - earlier.frame).abs() < 1e-6 {
            std::mem::swap(earlier, later);
            true
        } else {
            false
        }
    });
    std::borrow::Cow::Owned(sorted)
}

fn write_time_samples(
    out: &mut Rows<impl Write>,
    indent: &str,
    type_name: &str,
    attr_name: &str,
    track: &AnimTrack,
) -> io::Result<()> {
    let track = ordered_keys(track);
    writeln!(out, "{indent}{type_name} {attr_name}.timeSamples = {{")?;
    let mut sample = |frame: f64, v: [f64; 3], last: bool| -> io::Result<()> {
        let buf = out.row()?;
        buf.extend_from_slice(indent.as_bytes());
        buf.extend_from_slice(b"    ");
        geometry::number(buf, frame);
        buf.extend_from_slice(b": (");
        geometry::number(buf, v[0]);
        buf.extend_from_slice(b", ");
        geometry::number(buf, v[1]);
        buf.extend_from_slice(b", ");
        geometry::number(buf, v[2]);
        buf.extend_from_slice(if last { b")\n" } else { b"),\n" });
        Ok(())
    };
    for w in track.keyframes.windows(2) {
        let f0 = w[0].frame;
        let f1 = w[1].frame;
        let span = (f1 - f0).max(0.);
        match w[0].easing {
            Easing::Linear => sample(f0, w[0].value, false)?,
            Easing::Step => {
                sample(f0, w[0].value, false)?;
                if span > 1e-3 {
                    sample(f1 - 1e-3, w[0].value, false)?;
                }
            }
            _ => {
                let steps = (span.ceil().max(8.0) as usize).min(240);
                for s in 0..steps {
                    let f = f0 + span * (s as f64 / steps as f64);
                    if let Some(val) = track.sample(f) {
                        sample(f, val, false)?;
                    }
                }
            }
        }
    }
    if let Some(last) = track.keyframes.last() {
        sample(last.frame, last.value, true)?;
    }
    writeln!(out, "{indent}}}")
}

/// Generate a complete OpenUSD ASCII (`.usda` 1.0) stage document as a String.
pub fn export_usda_string(scene: &Scene) -> Result<String, String> {
    export_usda_string_with_aspect(scene, 4. / 3.)
}

/// Set the camera's film aspect to match the intended render gate.
pub fn export_usda_string_with_aspect(scene: &Scene, aspect: f64) -> Result<String, String> {
    let mut bytes = Vec::new();
    write_stage(&mut bytes, scene, prepare(scene, aspect)?).map_err(|e| e.to_string())?;
    String::from_utf8(bytes).map_err(|e| e.to_string())
}

struct Stage<'s> {
    used_mesh_ids: HashSet<&'s str>,
    fps: f64,
    start_tc: f64,
    end_tc: f64,
    cameras: String,
}

// Validate referenced geometry and camera tracks before touching an existing file.
fn prepare(scene: &Scene, aspect: f64) -> Result<Stage<'_>, String> {
    let fps = if scene.timeline.fps > 0.0 {
        scene.timeline.fps
    } else {
        30.0
    };
    let mut start_tc = scene.timeline.start_frame as f64;
    let mut end_tc = scene.timeline.end_frame as f64;
    if !scene.timeline.is_animated() && !scene.animations.is_empty() {
        let mut min_f = f64::INFINITY;
        let mut max_f = f64::NEG_INFINITY;
        for tr in &scene.animations {
            for kf in &tr.keyframes {
                min_f = min_f.min(kf.frame);
                max_f = max_f.max(kf.frame);
            }
        }
        if min_f.is_finite() && max_f.is_finite() {
            start_tc = min_f.min(start_tc);
            end_tc = max_f.max(end_tc);
        }
    }
    if end_tc < start_tc {
        end_tc = start_tc;
    }

    let mut used_mesh_ids = HashSet::new();
    for obj in scene.objects.values().filter(|obj| obj.visible) {
        let Some(mesh) = scene.meshes.get(&obj.mesh_id) else {
            continue;
        };
        if mesh.positions.is_empty() || mesh.indices.is_empty() || !used_mesh_ids.insert(obj.mesh_id.as_str()) {
            continue;
        }
        if mesh
            .indices
            .iter()
            .flatten()
            .any(|&i| i as usize >= mesh.positions.len())
        {
            return Err(format!(
                "USD mesh '{}' contains an out-of-range vertex index",
                obj.mesh_id
            ));
        }
    }
    let mut cameras = String::new();
    camera::write(&mut cameras, scene, start_tc, end_tc, aspect)?;
    Ok(Stage {
        used_mesh_ids,
        fps,
        start_tc,
        end_tc,
        cameras,
    })
}

fn write_stage(dst: impl Write, scene: &Scene, stage: Stage<'_>) -> io::Result<()> {
    let Stage {
        used_mesh_ids,
        fps,
        start_tc,
        end_tc,
        cameras,
    } = stage;
    let mut out = Rows::new(dst);
    writeln!(out, "#usda 1.0")?;
    writeln!(out, "(")?;
    writeln!(out, r#"    defaultPrim = "Scene""#)?;
    writeln!(out, r#"    doc = "Exported by NeoBlender neoblender-export""#)?;
    writeln!(out, "    endTimeCode = {}", fmt_num(end_tc))?;
    writeln!(out, "    metersPerUnit = {}", fmt_num(scene.units.to_meters_scale()))?;
    writeln!(out, "    startTimeCode = {}", fmt_num(start_tc))?;
    writeln!(out, "    framesPerSecond = {}", fmt_num(fps))?;
    writeln!(out, "    timeCodesPerSecond = {}", fmt_num(fps))?;
    writeln!(out, r#"    upAxis = "Z""#)?;
    writeln!(out, ")\n")?;

    writeln!(out, r#"def Xform "Scene""#)?;
    out.write_all(b"{\n")?;

    // 1. Collect & export UsdPreviewSurface Materials
    let mut all_mats: BTreeMap<String, Material> = scene.materials.clone();
    for obj in scene.objects.values() {
        if obj.visible && !obj.material_id.is_empty() && !all_mats.contains_key(&obj.material_id) {
            all_mats.insert(obj.material_id.clone(), Material::preset(&obj.material_id));
        }
    }

    let mut mat_usd_ident: HashMap<String, String> = HashMap::new();
    if !all_mats.is_empty() {
        let mut used_mat_names = HashSet::new();
        writeln!(out, r#"    def Scope "Materials""#)?;
        out.write_all(b"    {\n")?;
        for (mat_id, mat) in &all_mats {
            let ident = sanitize_usd_ident(mat_id, &mut used_mat_names);
            mat_usd_ident.insert(mat_id.clone(), ident.clone());

            let opacity = if mat.transmission > 0.0 {
                mat.alpha.min(1.0 - mat.transmission * 0.85).clamp(0.0, 1.0)
            } else {
                mat.alpha.clamp(0.0, 1.0)
            };

            writeln!(out, r#"        def Material "{}""#, ident)?;
            out.write_all(b"        {\n")?;
            writeln!(
                out,
                "            token outputs:surface.connect = </Scene/Materials/{}/PreviewSurface.outputs:surface>\n",
                ident
            )?;
            writeln!(out, r#"            def Shader "PreviewSurface""#)?;
            out.write_all(b"            {\n")?;
            writeln!(out, r#"                uniform token info:id = "UsdPreviewSurface""#)?;
            writeln!(
                out,
                "                color3f inputs:diffuseColor = {}",
                fmt_vec3_f32([
                    mat.base_color[0].clamp(0.0, 1.0),
                    mat.base_color[1].clamp(0.0, 1.0),
                    mat.base_color[2].clamp(0.0, 1.0),
                ])
            )?;
            if mat.clearcoat > 0.0 {
                writeln!(
                    out,
                    "                float inputs:clearcoat = {}",
                    fmt_num(clean_f32(mat.clearcoat.clamp(0.0, 1.0)) as f64)
                )?;
                writeln!(
                    out,
                    "                float inputs:clearcoatRoughness = {}",
                    fmt_num(clean_f32(mat.clearcoat_roughness.clamp(0.0, 1.0)) as f64)
                )?;
            }
            if mat.emission_strength > 0.0 {
                let em = [
                    mat.emission[0] * mat.emission_strength,
                    mat.emission[1] * mat.emission_strength,
                    mat.emission[2] * mat.emission_strength,
                ];
                if em[0] > 0.0 || em[1] > 0.0 || em[2] > 0.0 {
                    writeln!(
                        out,
                        "                color3f inputs:emissiveColor = {}",
                        fmt_vec3_f32(em)
                    )?;
                }
            }
            writeln!(
                out,
                "                float inputs:ior = {}",
                fmt_num(clean_f32(mat.ior.max(1.0)) as f64)
            )?;
            writeln!(
                out,
                "                float inputs:metallic = {}",
                fmt_num(clean_f32(mat.metallic.clamp(0.0, 1.0)) as f64)
            )?;
            writeln!(
                out,
                "                float inputs:opacity = {}",
                fmt_num(clean_f32(opacity) as f64)
            )?;
            writeln!(
                out,
                "                float inputs:roughness = {}",
                fmt_num(clean_f32(mat.roughness.clamp(0.0, 1.0)) as f64)
            )?;
            writeln!(out, "                token outputs:surface")?;
            out.write_all(b"            }\n")?;
            out.write_all(b"        }\n")?;
        }
        out.write_all(b"    }\n\n")?;
    }

    // 2. Include hidden ancestors needed to parent visible objects.
    let hierarchy = scene.visible_hierarchy();

    // 3. Emit reusable Mesh prototypes under abstract `class "_Prototypes"`
    let mut mesh_usd_ident: HashMap<String, String> = HashMap::new();
    if !used_mesh_ids.is_empty() {
        let mut used_proto_names = HashSet::new();
        writeln!(out, r#"    class "_Prototypes""#)?;
        out.write_all(b"    {\n")?;
        for (mesh_id, mesh) in &scene.meshes {
            if !used_mesh_ids.contains(mesh_id.as_str()) {
                continue;
            }
            let ident = sanitize_usd_ident(mesh_id, &mut used_proto_names);
            mesh_usd_ident.insert(mesh_id.clone(), ident.clone());

            let aabb = mesh.aabb();
            writeln!(out, r#"        def Mesh "{}""#, ident)?;
            out.write_all(b"        {\n")?;
            if aabb.is_valid() {
                writeln!(
                    out,
                    "            float3[] extent = [{}, {}]",
                    fmt_vec3(aabb.min.to_array()),
                    fmt_vec3(aabb.max.to_array())
                )?;
            }

            geometry::attributes(&mut out, mesh)?;
            writeln!(out, r#"            uniform token subdivisionScheme = "none""#)?;
            out.write_all(b"        }\n")?;
        }
        out.write_all(b"    }\n\n")?;
    }

    // Index only references to nonempty tracks. Sample each at the point
    // of use so a long animation never needs a second, expanded key table.
    let mut anim_trans = HashMap::new();
    let mut anim_rot = HashMap::new();
    let mut anim_scale = HashMap::new();
    for track in &scene.animations {
        if track.keyframes.is_empty() {
            continue;
        }
        let target = match track.channel {
            AnimChannel::Translation => &mut anim_trans,
            AnimChannel::RotationDeg => &mut anim_rot,
            AnimChannel::Scale => &mut anim_scale,
            _ => continue,
        };
        target.insert(track.target_id.as_str(), track);
    }

    // 5. Build parent -> children map for Xform hierarchy
    let mut root_objs = Vec::new();
    let mut child_objs: HashMap<&str, Vec<&str>> = HashMap::new();
    for (id, _, parent) in hierarchy {
        if let Some(pid) = parent {
            child_objs.entry(pid).or_default().push(id);
        } else {
            root_objs.push(id);
        }
    }

    struct EmitCtx<'a> {
        scene: &'a Scene,
        mat_usd_ident: &'a HashMap<String, String>,
        mesh_usd_ident: &'a HashMap<String, String>,
        anim_trans: &'a HashMap<&'a str, &'a AnimTrack>,
        anim_rot: &'a HashMap<&'a str, &'a AnimTrack>,
        anim_scale: &'a HashMap<&'a str, &'a AnimTrack>,
    }

    fn open_object(
        out: &mut Rows<impl Write>,
        ctx: &EmitCtx<'_>,
        obj_id: &str,
        depth: usize,
        sibling_names: &mut HashSet<String>,
    ) -> io::Result<HashSet<String>> {
        let obj = &ctx.scene.objects[obj_id];
        // Whitespace is cosmetic. Bound the indentation so a chain of
        // thousands of pivots has linear output size and stack usage.
        let indent = "    ".repeat(depth.min(32));
        let body_indent = "    ".repeat((depth + 1).min(32));
        let prim_name = sanitize_usd_ident(obj_id, sibling_names);

        let mat_binding = if obj.visible {
            ctx.mat_usd_ident.get(&obj.material_id)
        } else {
            None
        };

        if mat_binding.is_some() {
            writeln!(out, r#"{}def Xform "{}" ("#, indent, prim_name)?;
            writeln!(out, r#"{}prepend apiSchemas = ["MaterialBindingAPI"]"#, body_indent)?;
            writeln!(out, "{})", indent)?;
        } else {
            writeln!(out, r#"{}def Xform "{}""#, indent, prim_name)?;
        }
        writeln!(out, "{}{{", indent)?;

        if let Some(m_ident) = mat_binding {
            writeln!(
                out,
                "{}rel material:binding = </Scene/Materials/{}>",
                body_indent, m_ident
            )?;
        }

        // Translation (animated or static)
        if let Some(ts) = ctx.anim_trans.get(obj_id) {
            write_time_samples(out, &body_indent, "double3", "xformOp:translate", ts)?;
        } else {
            writeln!(
                out,
                "{}double3 xformOp:translate = {}",
                body_indent,
                fmt_vec3(obj.transform.translation)
            )?;
        }

        // Rotation XYZ degrees (animated or static)
        if let Some(rs) = ctx.anim_rot.get(obj_id) {
            write_time_samples(out, &body_indent, "float3", "xformOp:rotateXYZ", rs)?;
        } else {
            writeln!(
                out,
                "{}float3 xformOp:rotateXYZ = {}",
                body_indent,
                fmt_vec3(obj.transform.rotation_deg)
            )?;
        }

        // Scale (animated or static)
        if let Some(ss) = ctx.anim_scale.get(obj_id) {
            write_time_samples(out, &body_indent, "float3", "xformOp:scale", ss)?;
        } else {
            writeln!(
                out,
                "{}float3 xformOp:scale = {}",
                body_indent,
                fmt_vec3(obj.transform.scale)
            )?;
        }

        writeln!(
            out,
            r#"{}uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateXYZ", "xformOp:scale"]"#,
            body_indent
        )?;

        let mut local_child_names = HashSet::new();

        // Instanced reference to mesh prototype
        if obj.visible {
            if let Some(proto_ident) = ctx.mesh_usd_ident.get(&obj.mesh_id) {
                local_child_names.insert("Geometry".to_string());
                writeln!(out)?;
                writeln!(out, r#"{}def Mesh "Geometry" ("#, body_indent)?;
                writeln!(out, "{}    instanceable = true", body_indent)?;
                writeln!(
                    out,
                    "{}    prepend references = </Scene/_Prototypes/{}>",
                    body_indent, proto_ident
                )?;
                writeln!(out, "{})", body_indent)?;
                writeln!(out, "{}{{", body_indent)?;
                writeln!(out, "{}}}", body_indent)?;
            }
        }

        Ok(local_child_names)
    }

    let ctx = EmitCtx {
        scene,
        mat_usd_ident: &mat_usd_ident,
        mesh_usd_ident: &mesh_usd_ident,
        anim_trans: &anim_trans,
        anim_rot: &anim_rot,
        anim_scale: &anim_scale,
    };

    let top_names: HashSet<String> = HashSet::from([
        "Materials".to_string(),
        "_Prototypes".to_string(),
        "Cameras".to_string(),
        "Lights".to_string(),
    ]);

    // Keep one sibling namespace per open parent and write its closing
    // brace when that level is exhausted. Child order stays deterministic.
    let mut stack = vec![(root_objs.iter(), top_names)];
    while !stack.is_empty() {
        let depth = stack.len();
        let (ids, names) = stack.last_mut().unwrap();
        if let Some(&id) = ids.next() {
            if depth > 1 {
                writeln!(out)?;
            }
            let reserved = open_object(&mut out, &ctx, id, depth, names)?;
            let children = child_objs.get(id).map(Vec::as_slice).unwrap_or_default();
            stack.push((children.iter(), reserved));
        } else {
            stack.pop();
            if depth > 1 {
                writeln!(out, "{}}}", "    ".repeat((depth - 1).min(32)))?;
                if depth == 2 {
                    writeln!(out)?;
                }
            }
        }
    }

    // 6. Cameras, preflighted before opening the file.
    out.write_all(cameras.as_bytes())?;

    // 7. Export Lights (if present)
    if !scene.lights.is_empty() {
        let mut light_names = HashSet::new();
        writeln!(out, r#"    def Scope "Lights""#)?;
        out.write_all(b"    {\n")?;
        for light in &scene.lights {
            let ident = sanitize_usd_ident(&light.id, &mut light_names);
            let color = fmt_vec3_f32([
                light.color[0].clamp(0.0, 1.0),
                light.color[1].clamp(0.0, 1.0),
                light.color[2].clamp(0.0, 1.0),
            ]);
            let intensity = fmt_num(clean_f32(light.energy.max(0.0)) as f64);
            match &light.kind {
                LightKind::Sun { angle_deg, .. } => {
                    writeln!(out, r#"        def DistantLight "{}""#, ident)?;
                    out.write_all(b"        {\n")?;
                    writeln!(out, "            float inputs:angle = {}", fmt_num(*angle_deg))?;
                    writeln!(out, "            color3f inputs:color = {}", color)?;
                    writeln!(out, "            float inputs:intensity = {}", intensity)?;
                    out.write_all(b"        }\n")?;
                }
                LightKind::Point { position, radius } => {
                    writeln!(out, r#"        def SphereLight "{}""#, ident)?;
                    out.write_all(b"        {\n")?;
                    writeln!(out, "            color3f inputs:color = {}", color)?;
                    writeln!(out, "            float inputs:intensity = {}", intensity)?;
                    writeln!(out, "            float inputs:radius = {}", fmt_num(*radius))?;
                    writeln!(out, "            double3 xformOp:translate = {}", fmt_vec3(*position))?;
                    writeln!(
                        out,
                        r#"            uniform token[] xformOpOrder = ["xformOp:translate"]"#
                    )?;
                    out.write_all(b"        }\n")?;
                }
                LightKind::Area { position, size, .. } => {
                    writeln!(out, r#"        def RectLight "{}""#, ident)?;
                    out.write_all(b"        {\n")?;
                    writeln!(out, "            color3f inputs:color = {}", color)?;
                    writeln!(out, "            float inputs:intensity = {}", intensity)?;
                    writeln!(out, "            float inputs:width = {}", fmt_num(size[0]))?;
                    writeln!(out, "            float inputs:height = {}", fmt_num(size[1]))?;
                    writeln!(out, "            double3 xformOp:translate = {}", fmt_vec3(*position))?;
                    writeln!(
                        out,
                        r#"            uniform token[] xformOpOrder = ["xformOp:translate"]"#
                    )?;
                    out.write_all(b"        }\n")?;
                }
                LightKind::Spot {
                    position,
                    target,
                    spot_deg,
                    ..
                } => {
                    let dir = (Vec3::from_array(*target) - Vec3::from_array(*position)).normalized();
                    writeln!(out, r#"        def SphereLight "{}""#, ident)?;
                    out.write_all(b"        {\n")?;
                    writeln!(out, "            color3f inputs:color = {}", color)?;
                    writeln!(out, "            float inputs:intensity = {}", intensity)?;
                    writeln!(
                        out,
                        "            float inputs:shaping:cone:angle = {}",
                        fmt_num(*spot_deg * 0.5)
                    )?;
                    writeln!(out, "            double3 xformOp:translate = {}", fmt_vec3(*position))?;
                    writeln!(
                        out,
                        "            custom vector3d neoblender:spotDirection = {}",
                        fmt_vec3(dir.to_array())
                    )?;
                    writeln!(
                        out,
                        r#"            uniform token[] xformOpOrder = ["xformOp:translate"]"#
                    )?;
                    out.write_all(b"        }\n")?;
                }
            }
        }
        out.write_all(b"    }\n")?;
    }

    out.write_all(b"}\n")?;
    out.flush()
}

/// Export a NeoBlender `Scene` to an OpenUSD ASCII (`.usda`) file.
pub fn export_usda(scene: &Scene, out_path: &Path) -> Result<(), String> {
    export_usda_with_aspect(scene, out_path, 4. / 3.)
}

/// Export the stage with an explicit width-to-height camera ratio.
pub fn export_usda_with_aspect(scene: &Scene, out_path: &Path, aspect: f64) -> Result<(), String> {
    let stage = prepare(scene, aspect)?;
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create directory {}: {}", parent.display(), e))?;
        }
    }
    std::fs::File::create(out_path)
        .and_then(|file| write_stage(file, scene, stage))
        .map_err(|e| format!("Failed to write USDA {}: {}", out_path.display(), e))
}

#[cfg(test)]
mod stream_tests {
    use super::*;
    use neoblender_ir::{Keyframe, TriMesh};

    #[test]
    fn object_track_order_ties_and_steps_keep_the_last_near_duplicate() {
        let track = AnimTrack {
            target_id: "node".into(),
            channel: AnimChannel::Translation,
            keyframes: [(2., 9.), (0., 1.), (0.0000001, 2.), (0.0000002, 3.)]
                .map(|(frame, x)| Keyframe {
                    frame,
                    value: [x, 0., 0.],
                    easing: Easing::Step,
                })
                .to_vec(),
        };
        let mut rows = Rows::new(Vec::new());
        write_time_samples(&mut rows, "  ", "double3", "pos", &track).unwrap();
        assert_eq!(
            String::from_utf8(rows.finish().unwrap()).unwrap(),
            "  double3 pos.timeSamples = {\n      0: (3, 0, 0),\n      1.999: (3, 0, 0),\n      2: (9, 0, 0)\n  }\n"
        );
    }

    #[test]
    fn missing_uvs_use_source_normals_even_when_normals_need_regenerating() {
        let mesh = TriMesh {
            positions: vec![[1., 1., 4.], [1., 3., 4.], [1., 1., 5.]],
            indices: vec![[0, 1, 2]],
            normals: vec![[0., 1., 0.]],
            ..TriMesh::default()
        };
        let mut rows = Rows::new(Vec::new());
        geometry::attributes(&mut rows, &mesh).unwrap();
        let text = String::from_utf8(rows.finish().unwrap()).unwrap();
        assert!(text.contains("normals = [(1, 0, 0), (1, 0, 0), (1, 0, 0)]"));
        assert!(text.contains("primvars:st = [(1, 4), (1, 3), (1, 1)]"));
    }

    #[test]
    fn large_arrays_are_bounded_and_propagate_short_writes_and_flush_errors() {
        #[derive(Default)]
        struct Sink {
            written: usize,
            reject: bool,
        }
        impl Write for Sink {
            fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
                assert!(bytes.len() < 140 * 1024);
                if self.reject && self.written > 160_000 {
                    return Err(io::Error::other("device full"));
                }
                let n = bytes.len().min(127);
                self.written += n;
                Ok(n)
            }
            fn flush(&mut self) -> io::Result<()> {
                Err(io::Error::other("flush"))
            }
        }
        let mesh = TriMesh {
            positions: vec![[0.; 3], [1., 0., 0.], [0., 1., 0.]],
            indices: vec![[0, 1, 2]; 40_000],
            ..TriMesh::default()
        };
        let mut sink = Sink::default();
        let mut rows = Rows::new(&mut sink);
        geometry::attributes(&mut rows, &mesh).unwrap();
        assert_eq!(rows.flush().unwrap_err().to_string(), "flush");
        assert!(sink.written > 400_000);
        sink.written = 0;
        sink.reject = true;
        let error = geometry::attributes(&mut Rows::new(&mut sink), &mesh).unwrap_err();
        assert_eq!(error.to_string(), "device full");
    }
}
