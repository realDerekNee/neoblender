use hb_ir::{AnimChannel, AnimTrack, Easing, LightKind, Material, Scene, Vec3};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as FmtWrite;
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
    let c = clean_f64(v);
    if (c - c.round()).abs() < 1e-7 && c.abs() < 1e12 {
        format!("{}", c.round() as i64)
    } else {
        let s = format!("{:.6}", c);
        let s = s.trim_end_matches('0').trim_end_matches('.');
        if s == "-0" || s.is_empty() {
            "0".to_string()
        } else {
            s.to_string()
        }
    }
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

fn fmt_vec2(v: [f64; 2]) -> String {
    format!("({}, {})", fmt_num(v[0]), fmt_num(v[1]))
}

fn sample_track_for_usd(track: &AnimTrack) -> Vec<(f64, [f64; 3])> {
    if track.keyframes.is_empty() {
        return Vec::new();
    }
    let mut sorted = track.keyframes.clone();
    sorted.sort_by(|a, b| {
        a.frame
            .partial_cmp(&b.frame)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut kfs = Vec::with_capacity(sorted.len());
    for kf in sorted {
        if let Some(last) = kfs.last_mut() {
            let last_kf: &mut hb_ir::Keyframe = last;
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

    let all_linear = kfs.len() <= 1
        || kfs[..kfs.len() - 1]
            .iter()
            .all(|k| matches!(k.easing, Easing::Linear));
    if all_linear {
        return kfs.iter().map(|k| (k.frame, k.value)).collect();
    }

    let mut samples: Vec<(f64, [f64; 3])> = Vec::new();
    for w in kfs.windows(2) {
        let f0 = w[0].frame;
        let f1 = w[1].frame;
        let span = (f1 - f0).max(0.0);
        match w[0].easing {
            Easing::Linear => {
                samples.push((f0, w[0].value));
            }
            Easing::Step => {
                samples.push((f0, w[0].value));
                if span > 1e-3 {
                    samples.push((f1 - 1e-3, w[0].value));
                }
            }
            _ => {
                let steps = (span.ceil().max(8.0) as usize).min(240);
                for s in 0..steps {
                    let f = f0 + span * (s as f64 / steps as f64);
                    if let Some(val) = clean_track.sample(f) {
                        samples.push((f, val));
                    }
                }
            }
        }
    }
    if let Some(last) = kfs.last() {
        samples.push((last.frame, last.value));
    }
    samples
}

fn write_time_samples(
    out: &mut String,
    indent: &str,
    type_name: &str,
    attr_name: &str,
    samples: &[(f64, [f64; 3])],
) {
    let _ = writeln!(out, "{}{} {}.timeSamples = {{", indent, type_name, attr_name);
    for (idx, (frame, val)) in samples.iter().enumerate() {
        let comma = if idx + 1 < samples.len() { "," } else { "" };
        let _ = writeln!(
            out,
            "{}    {}: {}{}",
            indent,
            fmt_num(*frame),
            fmt_vec3(*val),
            comma
        );
    }
    let _ = writeln!(out, "{}}}", indent);
}

/// Generate a complete OpenUSD ASCII (`.usda` 1.0) stage document as a String.
pub fn export_usda_string(scene: &Scene) -> Result<String, String> {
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

    let mut out = String::with_capacity(8192);
    let _ = writeln!(out, "#usda 1.0");
    let _ = writeln!(out, "(");
    let _ = writeln!(out, r#"    defaultPrim = "Scene""#);
    let _ = writeln!(out, r#"    doc = "Exported by HyperBlend hb-export""#);
    let _ = writeln!(out, "    endTimeCode = {}", fmt_num(end_tc));
    let _ = writeln!(
        out,
        "    metersPerUnit = {}",
        fmt_num(scene.units.to_meters_scale())
    );
    let _ = writeln!(out, "    startTimeCode = {}", fmt_num(start_tc));
    let _ = writeln!(out, "    timeCodesPerSecond = {}", fmt_num(fps));
    let _ = writeln!(out, r#"    upAxis = "Z""#);
    let _ = writeln!(out, ")\n");

    let _ = writeln!(out, r#"def Xform "Scene""#);
    out.push_str("{\n");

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
        let _ = writeln!(out, r#"    def Scope "Materials""#);
        out.push_str("    {\n");
        for (mat_id, mat) in &all_mats {
            let ident = sanitize_usd_ident(mat_id, &mut used_mat_names);
            mat_usd_ident.insert(mat_id.clone(), ident.clone());

            let opacity = if mat.transmission > 0.0 {
                mat.alpha.min(1.0 - mat.transmission * 0.85).clamp(0.0, 1.0)
            } else {
                mat.alpha.clamp(0.0, 1.0)
            };

            let _ = writeln!(out, r#"        def Material "{}""#, ident);
            out.push_str("        {\n");
            let _ = writeln!(
                out,
                "            token outputs:surface.connect = </Scene/Materials/{}/PreviewSurface.outputs:surface>\n",
                ident
            );
            let _ = writeln!(out, r#"            def Shader "PreviewSurface""#);
            out.push_str("            {\n");
            let _ = writeln!(out, r#"                uniform token info:id = "UsdPreviewSurface""#);
            let _ = writeln!(
                out,
                "                color3f inputs:diffuseColor = {}",
                fmt_vec3_f32([
                    mat.base_color[0].clamp(0.0, 1.0),
                    mat.base_color[1].clamp(0.0, 1.0),
                    mat.base_color[2].clamp(0.0, 1.0),
                ])
            );
            if mat.clearcoat > 0.0 {
                let _ = writeln!(
                    out,
                    "                float inputs:clearcoat = {}",
                    fmt_num(clean_f32(mat.clearcoat.clamp(0.0, 1.0)) as f64)
                );
                let _ = writeln!(
                    out,
                    "                float inputs:clearcoatRoughness = {}",
                    fmt_num(clean_f32(mat.clearcoat_roughness.clamp(0.0, 1.0)) as f64)
                );
            }
            if mat.emission_strength > 0.0 {
                let em = [
                    mat.emission[0] * mat.emission_strength,
                    mat.emission[1] * mat.emission_strength,
                    mat.emission[2] * mat.emission_strength,
                ];
                if em[0] > 0.0 || em[1] > 0.0 || em[2] > 0.0 {
                    let _ = writeln!(
                        out,
                        "                color3f inputs:emissiveColor = {}",
                        fmt_vec3_f32(em)
                    );
                }
            }
            let _ = writeln!(
                out,
                "                float inputs:ior = {}",
                fmt_num(clean_f32(mat.ior.max(1.0)) as f64)
            );
            let _ = writeln!(
                out,
                "                float inputs:metallic = {}",
                fmt_num(clean_f32(mat.metallic.clamp(0.0, 1.0)) as f64)
            );
            let _ = writeln!(
                out,
                "                float inputs:opacity = {}",
                fmt_num(clean_f32(opacity) as f64)
            );
            let _ = writeln!(
                out,
                "                float inputs:roughness = {}",
                fmt_num(clean_f32(mat.roughness.clamp(0.0, 1.0)) as f64)
            );
            let _ = writeln!(out, "                token outputs:surface");
            out.push_str("            }\n");
            out.push_str("        }\n");
        }
        out.push_str("    }\n\n");
    }

    // 2. Determine visible objects and ancestor chain, plus referenced meshes
    let mut needed_objects: HashSet<String> = HashSet::new();
    let mut used_mesh_ids: HashSet<String> = HashSet::new();
    for (id, obj) in &scene.objects {
        if obj.visible {
            if let Some(m) = scene.meshes.get(&obj.mesh_id) {
                if !m.positions.is_empty() && !m.indices.is_empty() {
                    used_mesh_ids.insert(obj.mesh_id.clone());
                }
            }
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

    // 3. Emit reusable Mesh prototypes under abstract `class "_Prototypes"`
    let mut mesh_usd_ident: HashMap<String, String> = HashMap::new();
    if !used_mesh_ids.is_empty() {
        let mut used_proto_names = HashSet::new();
        let _ = writeln!(out, r#"    class "_Prototypes""#);
        out.push_str("    {\n");
        for (mesh_id, mesh) in &scene.meshes {
            if !used_mesh_ids.contains(mesh_id) {
                continue;
            }
            let ident = sanitize_usd_ident(mesh_id, &mut used_proto_names);
            mesh_usd_ident.insert(mesh_id.clone(), ident.clone());

            let aabb = mesh.aabb();
            let mut tmp_mesh;
            let normals: &[[f64; 3]] = if mesh.normals.len() == mesh.positions.len() {
                &mesh.normals
            } else {
                tmp_mesh = mesh.clone();
                tmp_mesh.compute_normals(tmp_mesh.smooth_angle_deg.max(30.0));
                &tmp_mesh.normals
            };
            let mut tmp_uv_mesh;
            let uvs: &[[f64; 2]] = if mesh.uvs.len() == mesh.positions.len() {
                &mesh.uvs
            } else {
                tmp_uv_mesh = mesh.clone();
                tmp_uv_mesh.compute_box_uvs();
                &tmp_uv_mesh.uvs
            };

            let _ = writeln!(out, r#"        def Mesh "{}""#, ident);
            out.push_str("        {\n");
            if aabb.is_valid() {
                let _ = writeln!(
                    out,
                    "            float3[] extent = [{}, {}]",
                    fmt_vec3(aabb.min.to_array()),
                    fmt_vec3(aabb.max.to_array())
                );
            }

            // faceVertexCounts
            let counts: Vec<&str> = vec!["3"; mesh.indices.len()];
            let _ = writeln!(out, "            int[] faceVertexCounts = [{}]", counts.join(", "));

            // faceVertexIndices
            let mut flat_idx = Vec::with_capacity(mesh.indices.len() * 3);
            for &[a, b, c] in &mesh.indices {
                flat_idx.push(a.to_string());
                flat_idx.push(b.to_string());
                flat_idx.push(c.to_string());
            }
            let _ = writeln!(
                out,
                "            int[] faceVertexIndices = [{}]",
                flat_idx.join(", ")
            );

            // normals
            let norm_strs: Vec<String> = normals.iter().map(|&n| fmt_vec3(n)).collect();
            let _ = writeln!(
                out,
                "            normal3f[] normals = [{}] (",
                norm_strs.join(", ")
            );
            let _ = writeln!(out, r#"                interpolation = "vertex""#);
            let _ = writeln!(out, "            )");

            // points
            let pt_strs: Vec<String> = mesh.positions.iter().map(|&p| fmt_vec3(p)).collect();
            let _ = writeln!(out, "            point3f[] points = [{}]", pt_strs.join(", "));

            // primvars:st (UVs)
            let uv_strs: Vec<String> = uvs.iter().map(|&u| fmt_vec2(u)).collect();
            let _ = writeln!(
                out,
                "            texCoord2f[] primvars:st = [{}] (",
                uv_strs.join(", ")
            );
            let _ = writeln!(out, r#"                interpolation = "vertex""#);
            let _ = writeln!(out, "            )");

            let _ = writeln!(out, r#"            uniform token subdivisionScheme = "none""#);
            out.push_str("        }\n");
        }
        out.push_str("    }\n\n");
    }

    // 4. Index object animation tracks by (target_id, channel kind)
    let mut anim_trans: HashMap<String, Vec<(f64, [f64; 3])>> = HashMap::new();
    let mut anim_rot: HashMap<String, Vec<(f64, [f64; 3])>> = HashMap::new();
    let mut anim_scale: HashMap<String, Vec<(f64, [f64; 3])>> = HashMap::new();

    for track in &scene.animations {
        let samples = sample_track_for_usd(track);
        if samples.is_empty() {
            continue;
        }
        match &track.channel {
            AnimChannel::Translation => {
                anim_trans.insert(track.target_id.clone(), samples);
            }
            AnimChannel::RotationDeg => {
                anim_rot.insert(track.target_id.clone(), samples);
            }
            AnimChannel::Scale => {
                anim_scale.insert(track.target_id.clone(), samples);
            }
            _ => {}
        }
    }

    // 5. Build parent -> children map for Xform hierarchy
    let mut root_objs: Vec<String> = Vec::new();
    let mut child_objs: HashMap<String, Vec<String>> = HashMap::new();

    for id in scene.objects.keys() {
        if !needed_objects.contains(id) {
            continue;
        }
        let obj = &scene.objects[id];
        let valid_parent = obj.parent.as_ref().and_then(|pid| {
            if pid == id || !needed_objects.contains(pid) {
                return None;
            }
            // Cycle guard
            let mut cur = Some(pid.as_str());
            let mut guard = 0;
            while let Some(c) = cur {
                if c == id {
                    return None;
                }
                guard += 1;
                if guard > scene.objects.len() {
                    return None;
                }
                cur = scene.objects.get(c).and_then(|o| o.parent.as_deref());
            }
            Some(pid.clone())
        });

        if let Some(pid) = valid_parent {
            child_objs.entry(pid).or_default().push(id.clone());
        } else {
            root_objs.push(id.clone());
        }
    }

    // Recursive Xform emitter
    struct EmitCtx<'a> {
        scene: &'a Scene,
        mat_usd_ident: &'a HashMap<String, String>,
        mesh_usd_ident: &'a HashMap<String, String>,
        child_objs: &'a HashMap<String, Vec<String>>,
        anim_trans: &'a HashMap<String, Vec<(f64, [f64; 3])>>,
        anim_rot: &'a HashMap<String, Vec<(f64, [f64; 3])>>,
        anim_scale: &'a HashMap<String, Vec<(f64, [f64; 3])>>,
    }

    fn emit_object(
        out: &mut String,
        ctx: &EmitCtx<'_>,
        obj_id: &str,
        depth: usize,
        sibling_names: &mut HashSet<String>,
    ) {
        let obj = &ctx.scene.objects[obj_id];
        let indent = "    ".repeat(depth);
        let body_indent = "    ".repeat(depth + 1);
        let prim_name = sanitize_usd_ident(obj_id, sibling_names);

        let mat_binding = if obj.visible {
            ctx.mat_usd_ident.get(&obj.material_id)
        } else {
            None
        };

        if mat_binding.is_some() {
            let _ = writeln!(out, r#"{}def Xform "{}" ("#, indent, prim_name);
            let _ = writeln!(out, r#"{}prepend apiSchemas = ["MaterialBindingAPI"]"#, body_indent);
            let _ = writeln!(out, "{})", indent);
        } else {
            let _ = writeln!(out, r#"{}def Xform "{}""#, indent, prim_name);
        }
        let _ = writeln!(out, "{}{{", indent);

        if let Some(m_ident) = mat_binding {
            let _ = writeln!(
                out,
                "{}rel material:binding = </Scene/Materials/{}>",
                body_indent, m_ident
            );
        }

        // Translation (animated or static)
        if let Some(ts) = ctx.anim_trans.get(obj_id) {
            write_time_samples(out, &body_indent, "double3", "xformOp:translate", ts);
        } else {
            let _ = writeln!(
                out,
                "{}double3 xformOp:translate = {}",
                body_indent,
                fmt_vec3(obj.transform.translation)
            );
        }

        // Rotation XYZ degrees (animated or static)
        if let Some(rs) = ctx.anim_rot.get(obj_id) {
            write_time_samples(out, &body_indent, "float3", "xformOp:rotateXYZ", rs);
        } else {
            let _ = writeln!(
                out,
                "{}float3 xformOp:rotateXYZ = {}",
                body_indent,
                fmt_vec3(obj.transform.rotation_deg)
            );
        }

        // Scale (animated or static)
        if let Some(ss) = ctx.anim_scale.get(obj_id) {
            write_time_samples(out, &body_indent, "float3", "xformOp:scale", ss);
        } else {
            let _ = writeln!(
                out,
                "{}float3 xformOp:scale = {}",
                body_indent,
                fmt_vec3(obj.transform.scale)
            );
        }

        let _ = writeln!(
            out,
            r#"{}uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateXYZ", "xformOp:scale"]"#,
            body_indent
        );

        let mut local_child_names = HashSet::new();

        // Instanced reference to mesh prototype
        if obj.visible {
            if let Some(proto_ident) = ctx.mesh_usd_ident.get(&obj.mesh_id) {
                local_child_names.insert("Geometry".to_string());
                let _ = writeln!(out);
                let _ = writeln!(out, r#"{}def Mesh "Geometry" ("#, body_indent);
                let _ = writeln!(out, "{}    instanceable = true", body_indent);
                let _ = writeln!(
                    out,
                    "{}    prepend references = </Scene/_Prototypes/{}>",
                    body_indent, proto_ident
                );
                let _ = writeln!(out, "{})", body_indent);
                let _ = writeln!(out, "{}{{", body_indent);
                let _ = writeln!(out, "{}}}", body_indent);
            }
        }

        // Recurse into child Xforms
        if let Some(children) = ctx.child_objs.get(obj_id) {
            for ch_id in children {
                let _ = writeln!(out);
                emit_object(out, ctx, ch_id, depth + 1, &mut local_child_names);
            }
        }

        let _ = writeln!(out, "{}}}", indent);
    }

    let ctx = EmitCtx {
        scene,
        mat_usd_ident: &mat_usd_ident,
        mesh_usd_ident: &mesh_usd_ident,
        child_objs: &child_objs,
        anim_trans: &anim_trans,
        anim_rot: &anim_rot,
        anim_scale: &anim_scale,
    };

    let mut top_names: HashSet<String> = HashSet::from([
        "Materials".to_string(),
        "_Prototypes".to_string(),
        "Cameras".to_string(),
        "Lights".to_string(),
    ]);

    for root_id in &root_objs {
        emit_object(&mut out, &ctx, root_id, 1, &mut top_names);
        let _ = writeln!(out);
    }

    // 6. Export Cameras (if present)
    if !scene.cameras.is_empty() {
        let mut cam_names = HashSet::new();
        let _ = writeln!(out, r#"    def Scope "Cameras""#);
        out.push_str("    {\n");
        for cam in &scene.cameras {
            let ident = sanitize_usd_ident(&cam.id, &mut cam_names);
            let _ = writeln!(out, r#"        def Camera "{}""#, ident);
            out.push_str("        {\n");
            let _ = writeln!(
                out,
                "            float focalLength = {}",
                fmt_num(cam.lens_mm)
            );
            let _ = writeln!(
                out,
                "            float horizontalAperture = {}",
                fmt_num(cam.sensor_width_mm)
            );
            let _ = writeln!(
                out,
                "            double3 xformOp:translate = {}",
                fmt_vec3(cam.position)
            );
            let _ = writeln!(
                out,
                r#"            uniform token[] xformOpOrder = ["xformOp:translate"]"#
            );
            out.push_str("        }\n");
        }
        out.push_str("    }\n\n");
    }

    // 7. Export Lights (if present)
    if !scene.lights.is_empty() {
        let mut light_names = HashSet::new();
        let _ = writeln!(out, r#"    def Scope "Lights""#);
        out.push_str("    {\n");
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
                    let _ = writeln!(out, r#"        def DistantLight "{}""#, ident);
                    out.push_str("        {\n");
                    let _ = writeln!(out, "            float inputs:angle = {}", fmt_num(*angle_deg));
                    let _ = writeln!(out, "            color3f inputs:color = {}", color);
                    let _ = writeln!(out, "            float inputs:intensity = {}", intensity);
                    out.push_str("        }\n");
                }
                LightKind::Point { position, radius } => {
                    let _ = writeln!(out, r#"        def SphereLight "{}""#, ident);
                    out.push_str("        {\n");
                    let _ = writeln!(out, "            color3f inputs:color = {}", color);
                    let _ = writeln!(out, "            float inputs:intensity = {}", intensity);
                    let _ = writeln!(out, "            float inputs:radius = {}", fmt_num(*radius));
                    let _ = writeln!(
                        out,
                        "            double3 xformOp:translate = {}",
                        fmt_vec3(*position)
                    );
                    let _ = writeln!(
                        out,
                        r#"            uniform token[] xformOpOrder = ["xformOp:translate"]"#
                    );
                    out.push_str("        }\n");
                }
                LightKind::Area {
                    position,
                    size,
                    ..
                } => {
                    let _ = writeln!(out, r#"        def RectLight "{}""#, ident);
                    out.push_str("        {\n");
                    let _ = writeln!(out, "            color3f inputs:color = {}", color);
                    let _ = writeln!(out, "            float inputs:intensity = {}", intensity);
                    let _ = writeln!(out, "            float inputs:width = {}", fmt_num(size[0]));
                    let _ = writeln!(out, "            float inputs:height = {}", fmt_num(size[1]));
                    let _ = writeln!(
                        out,
                        "            double3 xformOp:translate = {}",
                        fmt_vec3(*position)
                    );
                    let _ = writeln!(
                        out,
                        r#"            uniform token[] xformOpOrder = ["xformOp:translate"]"#
                    );
                    out.push_str("        }\n");
                }
                LightKind::Spot {
                    position,
                    target,
                    spot_deg,
                    ..
                } => {
                    let dir = (Vec3::from_array(*target) - Vec3::from_array(*position)).normalized();
                    let _ = writeln!(out, r#"        def SphereLight "{}""#, ident);
                    out.push_str("        {\n");
                    let _ = writeln!(out, "            color3f inputs:color = {}", color);
                    let _ = writeln!(out, "            float inputs:intensity = {}", intensity);
                    let _ = writeln!(
                        out,
                        "            float inputs:shaping:cone:angle = {}",
                        fmt_num(*spot_deg * 0.5)
                    );
                    let _ = writeln!(
                        out,
                        "            double3 xformOp:translate = {}",
                        fmt_vec3(*position)
                    );
                    let _ = writeln!(
                        out,
                        "            custom vector3d hyperblend:spotDirection = {}",
                        fmt_vec3(dir.to_array())
                    );
                    let _ = writeln!(
                        out,
                        r#"            uniform token[] xformOpOrder = ["xformOp:translate"]"#
                    );
                    out.push_str("        }\n");
                }
            }
        }
        out.push_str("    }\n");
    }

    out.push_str("}\n");
    Ok(out)
}

/// Export a HyperBlend `Scene` to an OpenUSD ASCII (`.usda`) file.
pub fn export_usda(scene: &Scene, out_path: &Path) -> Result<(), String> {
    let text = export_usda_string(scene)?;
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create directory {}: {}", parent.display(), e))?;
        }
    }
    std::fs::write(out_path, text)
        .map_err(|e| format!("Failed to write USDA {}: {}", out_path.display(), e))
}
