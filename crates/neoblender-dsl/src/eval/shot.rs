//! `shot(preset, subject, ...)`: a designed camera + backdrop + lights + world + grade in one call
//! (`neoblender_kernel::shot`). The call creates the shot's camera, world, look and grade at once; its lights and
//! backdrop are placeholders posed from the finished scene at the end of every script, like `light_rig`.
use super::{unknown_with_hint, EvalArgs, ManagedLight, SceneSession, Value};
use neoblender_ir::{AutoFrameSpec, Camera, Grade, Light, LightKind, ProceduralTex, SceneObject, Transform, TriMesh};
use neoblender_kernel::shot::{self, Backdrop, ShotFraming, ShotSpec};

const ARGS: &[&str] = &[
    "preset", "subject", "angle", "lens", "fill", "backdrop", "color", "key", "side", "dof", "fstop", "cam", "id",
    "look", "bloom", "exposure", "view", "aspect", "copies", "colors", "balance", "fan",
];

impl SceneSession {
    /// `shot("hero_dark", subject=phone, angle=, lens=, fill=, backdrop=, color=, key=, side=, dof=, fstop=, cam=,
    /// look=, exposure=, view=, id=, balance=)`.
    pub(super) fn shot(&mut self, a: &EvalArgs) -> Result<Value, String> {
        let mut names: Vec<&String> = a.kw.keys().collect();
        names.sort();
        if let Some(bad) = names.into_iter().find(|k| !ARGS.contains(&k.as_str())) {
            return Err(format!("shot: {}", unknown_with_hint("argument", bad, ARGS)));
        }
        let pname = a.str_or(0, "preset", "hero_light")?;
        let preset = shot::preset(&pname)
            .ok_or_else(|| format!("shot: {}", unknown_with_hint("preset", &pname, &shot::preset_names())))?;
        let as_name = |v: &Value| -> Result<String, String> {
            match v {
                Value::String(s) | Value::ObjectRef(s) => Ok(s.clone()),
                Value::Mesh(_) => Err(
                    "shot: subject must be a scene object (an unnamed or `_helper` mesh is not in the scene)".into(),
                ),
                other => Err(format!(
                    "shot: subject must be \"all\", an object or a list of objects, got {}",
                    other.kind_name()
                )),
            }
        };
        let mut subject = match a.get(1, "subject") {
            None => Vec::new(),
            Some(Value::List(xs) | Value::Tuple(xs)) => xs.iter().map(as_name).collect::<Result<Vec<_>, _>>()?,
            Some(v) => vec![as_name(v)?],
        };
        if subject.iter().any(|s| s == "all") {
            subject.clear();
        }
        let id = a.str_or(99, "id", "shot")?;
        if id.is_empty() {
            return Err("shot: id= must not be empty".into());
        }
        let backdrop = match a.kw.get("backdrop") {
            None => preset.backdrop,
            Some(v) => {
                let s = v.as_str("backdrop")?;
                Backdrop::parse(&s)
                    .ok_or_else(|| format!("shot: {}", unknown_with_hint("backdrop", &s, &["cyc", "floor", "none"])))?
            }
        };
        let backdrop_color = a.kw.get("color").map(|v| v.as_color("color")).transpose()?;
        let key_stops = a.f64_or(99, "key", 0.0)?;
        if !key_stops.is_finite() || key_stops.abs() > 8.0 {
            return Err(format!(
                "shot: key={key_stops}: stops on every light, -8..8 (0 = the preset's)"
            ));
        }
        let key_right = match a.str_or(99, "side", "right")?.to_ascii_lowercase().as_str() {
            "right" => true,
            "left" => false,
            other => {
                return Err(format!(
                    "shot: side=\"{other}\": use \"right\" or \"left\" (the key's side as the camera sees it)"
                ))
            }
        };
        let dof_blur_px = match a.kw.get("dof") {
            None => None,
            Some(Value::Bool(false)) => Some(0.0),
            Some(Value::Bool(true)) => None,
            Some(v) => {
                let px = v.as_f64("dof")?;
                if !(0.0..=40.0).contains(&px) {
                    return Err(format!(
                        "shot: dof={px}: pixels of blur allowed on the subject's nearest point at 1920 wide (0 = off)"
                    ));
                }
                Some(px)
            }
        };
        let fstop = a.kw.get("fstop").map(|v| v.as_f64("fstop")).transpose()?;
        if let Some(n) = fstop {
            if !(0.7..=64.0).contains(&n) {
                return Err(format!("shot: fstop={n}: give an f-number such as 2.8, 5.6 or 11"));
            }
        }
        let (camera, own_camera) = match a.kw.get("cam") {
            Some(v) => {
                let c = v.as_str("cam")?;
                if !self.scene.cameras.iter().any(|x| x.id == c) {
                    let ids: Vec<&str> = self.scene.cameras.iter().map(|c| c.id.as_str()).collect();
                    return Err(format!(
                        "shot: cam=\"{c}\": no such camera (cameras: {}); leave cam= out and the shot brings its own",
                        ids.join(", ")
                    ));
                }
                (c, false)
            }
            None => (id.clone(), true),
        };

        // Re-shooting replaces the previous shot with this id (its lights, backdrop and hidden floors).
        self.drop_shot(&id);

        let mut framing = None;
        if own_camera {
            let ang =
                a.kw.get("angle")
                    .map(|v| v.as_vec2("angle"))
                    .transpose()?
                    .unwrap_or([preset.angle.0, preset.angle.1]);
            let lens = a.f64_or(99, "lens", preset.lens_mm)?;
            if !(8.0..=600.0).contains(&lens) {
                return Err(format!("shot: lens={lens}: focal length in mm (full frame), 8..600"));
            }
            let fill = a.f64_or(99, "fill", preset.fill)?;
            if !(0.2..=2.0).contains(&fill) {
                return Err(format!(
                    "shot: fill={fill}: how much of the frame the subject spans, 0.2..2 (1 = edge to edge, above 1 crops)"
                ));
            }
            let aspect = match a.kw.get("aspect") {
                None => self.shot_aspect,
                Some(Value::String(s)) => parse_aspect(s).ok_or_else(|| {
                    format!("shot: aspect=\"{s}\": use a ratio such as \"16:9\", \"4:5\", \"1:1\" or \"2.39:1\"")
                })?,
                Some(v) => {
                    let ratio = v.as_f64("aspect")?;
                    if !(0.2..=5.0).contains(&ratio) {
                        return Err("shot: aspect must be width / height in 0.2..5, e.g. 4/5".into());
                    }
                    ratio
                }
            };
            framing = Some(ShotFraming {
                azimuth_deg: ang[0],
                elevation_deg: ang[1],
                lens_mm: lens,
                fill,
                aspect,
                headroom: 0.1,
            });
            let cam = Camera {
                id: id.clone(),
                position: [4.0, -4.0, 3.0],
                target: [0.0, 0.0, 0.5],
                up: [0.0, 0.0, 1.0],
                lens_mm: lens,
                sensor_width_mm: 36.0,
                dof_fstop: None,
                dof_focus_dist: None,
                auto_frame: Some(AutoFrameSpec {
                    target_ids: subject.clone(),
                    azimuth_deg: ang[0],
                    elevation_deg: ang[1],
                    fill: fill.min(0.95),
                }),
                up_keys: Vec::new(),
            };
            // The shot's camera is the active one (the first).
            self.scene.cameras.retain(|c| c.id != id);
            self.scene.cameras.insert(0, cam);
        }

        // World, look and grade: set now, so a later env(...) / look(...) in the script can still change them.
        let env = &mut self.scene.environment;
        env.preset = preset.env;
        env.strength = preset.env_strength;
        env.bg_color = preset.env_color;
        env.hdri_path = None;
        env.sky = None;
        env.haze = None;
        env.fog_density = 0.0;
        let look = match a.kw.get("look") {
            None => Some(preset.look),
            Some(v) => {
                let s = v.as_str("look")?;
                if s.eq_ignore_ascii_case("none") || s.eq_ignore_ascii_case("off") {
                    None
                } else {
                    Some(neoblender_ir::LookSettings::preset(&s).ok_or_else(|| {
                        format!(
                            "shot: {}",
                            unknown_with_hint("look", &s, neoblender_ir::LookSettings::PRESET_NAMES)
                        )
                    })?)
                }
            }
        };
        env.look = look.filter(|l| !l.is_off());
        let bloom = a.f64_or(99, "bloom", preset.bloom as f64)? as f32;
        env.bloom = shot::bloom_settings(bloom.clamp(0.0, 2.0));
        let view = a.str_or(99, "view", preset.view)?;
        let exposure = a.f64_or(99, "exposure", preset.exposure as f64)? as f32;
        env.grade = Some(Grade {
            view: Some(view),
            exposure: Some(exposure),
        });

        let copies = a.f64_or(99, "copies", if preset.name == "lineup" { 4.0 } else { 1.0 })?;
        if !(1.0..=12.0).contains(&copies) || copies.fract() != 0.0 {
            return Err(format!(
                "shot: copies={copies}: how many of the subject stand side by side, 1..12"
            ));
        }
        let colors = match a.kw.get("colors") {
            None => Vec::new(),
            Some(Value::List(xs) | Value::Tuple(xs)) => {
                xs.iter().map(|x| x.as_color("colors")).collect::<Result<Vec<_>, _>>()?
            }
            Some(v) => vec![v.as_color("colors")?],
        };
        let fan_deg = a.f64_or(99, "fan", 0.0)?;
        if !(-45.0..=45.0).contains(&fan_deg) {
            return Err(format!(
                "shot: fan={fan_deg}: degrees each copy turns more than the one before, -45..45"
            ));
        }
        let balance = match a.kw.get("balance") {
            None => None,
            Some(v) => {
                let s = v.as_str("balance")?;
                Some(shot::balance(&s).ok_or_else(|| {
                    format!(
                        "shot: balance=\"{s}\": use one of {} (the cells of the --lights sheet)",
                        shot::balance_names().join(", ")
                    )
                })?)
            }
        };
        let spec = ShotSpec {
            id: id.clone(),
            preset,
            subject,
            camera,
            own_camera,
            backdrop,
            backdrop_color,
            key_stops,
            key_right,
            dof_blur_px,
            fstop,
            dropped: Vec::new(),
            framing,
            copies: copies as u32,
            colors,
            fan_deg,
            balance,
            capture: self.shot_capture,
        };
        // Placeholder lights and backdrop: posed at the end of the script.
        for lid in spec.light_ids() {
            self.release_managed_light(&lid);
            self.put_light(Light {
                id: lid,
                kind: LightKind::Area {
                    position: [0.0, 0.0, 1.0],
                    target: [0.0; 3],
                    size: [1.0, 1.0],
                },
                color: [1.0; 3],
                energy: 0.0,
            });
        }
        if backdrop != Backdrop::None {
            let bid = spec.backdrop_id();
            let mesh_key = format!("mesh_{bid}");
            self.put_mesh(mesh_key.clone(), TriMesh::new(Vec::new(), Vec::new()));
            self.put_object(SceneObject {
                id: bid.clone(),
                mesh_id: mesh_key,
                material_id: bid.clone(),
                transform: Transform::IDENTITY,
                parent: None,
                rig_attach: None,
                visible: true,
                collection: "shot".into(),
                tags: vec!["backdrop".into()],
            });
        }
        self.managed_lights.push(ManagedLight::Shot {
            spec: Box::new(spec),
            line: self.line,
            hidden: Vec::new(),
        });
        Ok(Value::Unit)
    }

    /// Removes the copies a line-up shot made (objects tagged `shot_copy:<id>` and their recoloured materials).
    fn drop_copies(&mut self, id: &str) {
        let tag = format!("shot_copy:{id}");
        let gone: Vec<(String, String)> = self
            .scene
            .objects
            .values()
            .filter(|o| o.tags.contains(&tag))
            .map(|o| (o.id.clone(), o.material_id.clone()))
            .collect();
        for (oid, mid) in gone {
            self.take_object(&oid);
            if mid.contains("__shot") {
                self.scene.materials.remove(&mid);
            }
        }
    }

    /// A line-up: the subject's objects copied side by side along the camera's right, `colors` on each copy's main
    /// material (the subject material with the most area). Returns the copies' ids.
    fn make_copies(&mut self, ev: &neoblender_ir::EvaluatedFrame, spec: &ShotSpec) -> Result<Vec<String>, String> {
        if spec.copies <= 1 {
            return Ok(Vec::new());
        }
        let f = spec.framing.as_ref();
        let az = f.map(|f| f.azimuth_deg).unwrap_or(spec.preset.angle.0).to_radians();
        let right = neoblender_ir::Vec3::new(az.cos(), az.sin(), 0.0);
        let back = neoblender_ir::Vec3::new(-az.sin(), az.cos(), 0.0);
        let sb = shot::subject_box(&self.scene, ev, &spec.subject)?;
        let ext = sb.max - sb.min;
        let centre = sb.center();
        let width = (ext.x * right.x).abs() + (ext.y * right.y).abs();
        // Overlapping row: each copy a little to the right and behind the one before (as product line-ups are shot).
        let pitch = width * 0.55;
        let ids: Vec<String> = if spec.subject.is_empty() {
            ev.object_aabb
                .keys()
                .filter(|id| {
                    self.scene
                        .objects
                        .get(*id)
                        .is_some_and(|o| o.visible && !o.tags.iter().any(|t| t == "floor" || t == "backdrop"))
                })
                .cloned()
                .collect()
        } else {
            spec.subject.clone()
        };
        // Main material: the colour of the product — the most visible area among its non-metal, opaque materials (a
        // phone's back, a speaker's fabric), else the most visible area overall.
        // Area the camera sees: triangles facing it whose centre is not hidden by another part (a phone's screen
        // faces away; the inside face of a thin screen plate faces the camera but is hidden by the body).
        let el = f.map(|f| f.elevation_deg).unwrap_or(spec.preset.angle.1).to_radians();
        let toward_cam = neoblender_ir::Vec3::new(el.cos() * az.sin(), -el.cos() * az.cos(), el.sin());
        let mut all = TriMesh::new(Vec::new(), Vec::new());
        let mut tri_mat: Vec<(String, bool)> = Vec::new();
        for id in &ids {
            if let Some(o) = self.scene.objects.get(id) {
                if let (Some(m), Some(mat), Some(w)) = (
                    self.scene.meshes.get(&o.mesh_id),
                    self.scene.materials.get(&o.material_id),
                    ev.object_world.get(id),
                ) {
                    let wm = m.transformed(w);
                    let base = all.positions.len() as u32;
                    all.positions.extend_from_slice(&wm.positions);
                    all.indices.extend(wm.indices.iter().map(|t| t.map(|i| i + base)));
                    let paint = mat.metallic < 0.5 && mat.transmission < 0.5;
                    tri_mat.extend(std::iter::repeat_n((o.material_id.clone(), paint), wm.indices.len()));
                }
            }
        }
        let bvh = neoblender_kernel::MeshBvh::build(&all);
        let eps = sb.diagonal() * 1e-4;
        let mut area: std::collections::BTreeMap<String, (f64, bool)> = Default::default();
        for (t, tri) in all.indices.iter().enumerate() {
            let [p, q, r] = tri.map(|i| neoblender_ir::Vec3::from_array(all.positions[i as usize]));
            let c = (q - p).cross(r - p);
            let facing = c.normalized().dot(toward_cam);
            if facing <= 0.0 {
                continue;
            }
            let centre = (p + q + r) / 3.0;
            let ray = neoblender_ir::Ray::new(centre + toward_cam * eps, toward_cam);
            if bvh.raycast(&all, &ray, 0.0, f64::INFINITY).is_some() {
                continue;
            }
            let (mid, paint) = &tri_mat[t];
            let e = area.entry(mid.clone()).or_insert((0.0, *paint));
            e.0 += 0.5 * c.length() * facing;
        }
        let main = area
            .iter()
            .filter(|(_, (_, paint))| *paint)
            .max_by(|a, b| a.1 .0.total_cmp(&b.1 .0))
            .or_else(|| area.iter().max_by(|a, b| a.1 .0.total_cmp(&b.1 .0)))
            .map(|(k, _)| k.clone());
        let tag = format!("shot_copy:{}", spec.id);
        let mut made = Vec::new();
        for k in 1..spec.copies {
            // Each copy steps right and toward the camera, so its camera plateau overlaps the one behind it and
            // stays in view (as in product line-ups).
            let offset = right * (pitch * k as f64) - back * (0.5 * width * k as f64);
            let color = spec.colors.get(k as usize - 1).copied();
            // The colour goes on the main material and on every paint material of the same colour family (a camera
            // plateau a shade darker than the back stays a shade darker in the new colour).
            let mut recolored: std::collections::BTreeMap<String, String> = Default::default();
            if let (Some(c), Some(m)) = (color, main.as_ref()) {
                if let Some(base) = self.scene.materials.get(m).cloned() {
                    let lum = |v: [f32; 3]| 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2];
                    let chroma = |v: [f32; 3]| {
                        let t = (v[0] + v[1] + v[2]).max(1e-6);
                        [v[0] / t, v[1] / t, v[2] / t]
                    };
                    let (lm, cm) = (lum(base.base_color).max(1e-6), chroma(base.base_color));
                    let family: Vec<String> = ids
                        .iter()
                        .filter_map(|id| self.scene.objects.get(id).map(|o| o.material_id.clone()))
                        .collect::<std::collections::BTreeSet<_>>()
                        .into_iter()
                        .filter(|mid| {
                            self.scene.materials.get(mid).is_some_and(|f| {
                                let r = lum(f.base_color) / lm;
                                let cf = chroma(f.base_color);
                                let d = (0..3).map(|i| (cf[i] - cm[i]).abs()).fold(0.0f32, f32::max);
                                mid == m
                                    || (f.metallic < 0.5
                                        && f.transmission < 0.5
                                        && (0.4..=2.5).contains(&r)
                                        && d < 0.05)
                            })
                        })
                        .collect();
                    for fid in family {
                        let Some(mut mat) = self.scene.materials.get(&fid).cloned() else {
                            continue;
                        };
                        let shade = lum(mat.base_color) / lm;
                        let nid = format!("{fid}__shot{k}");
                        mat.name = nid.clone();
                        let old = mat.base_color;
                        mat.base_color = c.map(|x| (x * shade).clamp(0.0, 1.0));
                        // A texture's second colour (grain, checker) keeps its ratio to the base in the new colour.
                        let follow = |c2: &mut [f32; 3]| {
                            for i in 0..3 {
                                c2[i] = (mat.base_color[i] * c2[i] / old[i].max(1e-4)).clamp(0.0, 1.0);
                            }
                        };
                        match &mut mat.procedural {
                            ProceduralTex::Noise { color2, .. }
                            | ProceduralTex::Checker { color2, .. }
                            | ProceduralTex::WoodGrain { color2, .. }
                            | ProceduralTex::Marble { color2, .. } => follow(color2),
                            _ => {}
                        }
                        self.scene.materials.insert(nid.clone(), mat);
                        recolored.insert(fid, nid);
                    }
                }
            }
            for id in &ids {
                let Some(o) = self.scene.objects.get(id).cloned() else {
                    continue;
                };
                let mut c = o.clone();
                c.id = format!("{id}__shot{k}");
                if let Some(p) = &o.parent {
                    if ids.contains(p) {
                        c.parent = Some(format!("{p}__shot{k}"));
                    }
                }
                if c.parent.as_ref().is_none_or(|p| !p.ends_with(&format!("__shot{k}"))) {
                    // Fanned: the copy turns about the vertical axis through the subject's centre (moved with it),
                    // composed on the part's own transform (parts carry z-only or no rotation).
                    let turn = spec.fan_deg * k as f64;
                    let tr = &mut c.transform;
                    if turn != 0.0 && tr.rotation_deg[0] == 0.0 && tr.rotation_deg[1] == 0.0 {
                        let (sn, cs) = turn.to_radians().sin_cos();
                        let (dx, dy) = (tr.translation[0] - centre.x, tr.translation[1] - centre.y);
                        tr.translation[0] = centre.x + cs * dx - sn * dy;
                        tr.translation[1] = centre.y + sn * dx + cs * dy;
                        tr.rotation_deg[2] += turn;
                    }
                    let t = &mut c.transform.translation;
                    t[0] += offset.x;
                    t[1] += offset.y;
                    t[2] += offset.z;
                }
                if let Some(nid) = recolored.get(&o.material_id) {
                    c.material_id = nid.clone();
                }
                c.tags.push(tag.clone());
                made.push(c.id.clone());
                if let Some(v) = self.scene.ray_visibility.get(id).copied() {
                    self.scene.ray_visibility.insert(c.id.clone(), v);
                }
                self.put_object(c);
            }
        }
        Ok(made)
    }

    /// Removes the shot `id` (lights, backdrop object, its camera stays) and shows the floors it hid.
    fn drop_shot(&mut self, id: &str) {
        let mut gone: Vec<(Vec<String>, String, Vec<String>)> = Vec::new();
        self.managed_lights.retain(|m| match m {
            ManagedLight::Shot { spec, hidden, .. } if spec.id == id => {
                gone.push((spec.light_ids(), spec.backdrop_id(), hidden.clone()));
                false
            }
            _ => true,
        });
        self.drop_copies(id);
        for (lights, backdrop, hidden) in gone {
            self.scene.lights.retain(|l| !lights.contains(&l.id));
            if let Some(o) = self.take_object(&backdrop) {
                self.remove_mesh(&o.mesh_id);
                self.scene.materials.remove(&o.material_id);
            }
            for h in hidden {
                if let Some(o) = self.scene.objects.get_mut(&h) {
                    o.visible = true;
                }
            }
        }
    }

    /// Poses one shot from the finished scene: lights, backdrop mesh and material, depth of field; hides flat
    /// floors of the script's own that sit where the shot's backdrop goes. Returns the hidden ids.
    pub(super) fn resolve_one_shot(
        &mut self,
        ev: &neoblender_ir::EvaluatedFrame,
        spec: &ShotSpec,
        previously_hidden: &[String],
    ) -> Result<Vec<String>, String> {
        for h in previously_hidden {
            if let Some(o) = self.scene.objects.get_mut(h) {
                o.visible = true;
            }
        }
        // A line-up's copies first: framing and lights see the whole row.
        self.drop_copies(&spec.id);
        let copies = self.make_copies(ev, spec)?;
        let extended;
        let spec = if copies.is_empty() {
            spec
        } else {
            let mut s = spec.clone();
            if s.subject.is_empty() {
                s.subject = ev
                    .object_aabb
                    .keys()
                    .filter(|id| {
                        self.scene
                            .objects
                            .get(*id)
                            .is_some_and(|o| o.visible && !o.tags.iter().any(|t| t == "floor" || t == "backdrop"))
                    })
                    .cloned()
                    .collect();
            }
            s.subject.extend(copies);
            extended = s;
            &extended
        };
        let rows;
        let ev = if spec.copies > 1 {
            rows = neoblender_kernel::evaluate_frame(&self.scene, ev.frame);
            &rows
        } else {
            ev
        };
        // The shot's own camera: framed on the subject's projected box (then the lights follow it).
        let refit;
        let ev = if let Some(f) = &spec.framing {
            let mut sb = shot::subject_box(&self.scene, ev, &spec.subject)?;
            // A floating subject's shadow is part of the picture: frame down to the floor under it.
            if spec.preset.frame_below > 0.0 && spec.backdrop != Backdrop::None {
                sb.min.z -= spec.preset.frame_below * (sb.max.z - sb.min.z);
            }
            if spec.preset.floor_drop > 0.0 && spec.backdrop != Backdrop::None {
                // Down to where the shadow sits, not the whole drop: the subject stays large and central.
                sb.min.z -= spec.preset.floor_drop * (sb.max.z - sb.min.z) * 0.75;
            }
            let mut corners: Vec<neoblender_ir::Vec3> = Vec::new();
            let mut add_box = |b: &neoblender_ir::Aabb| {
                for i in 0..8 {
                    corners.push(neoblender_ir::Vec3::new(
                        if i & 1 == 0 { b.min.x } else { b.max.x },
                        if i & 2 == 0 { b.min.y } else { b.max.y },
                        if i & 4 == 0 { b.min.z } else { b.max.z },
                    ));
                }
            };
            for id in &spec.subject {
                if let Some(b) = ev.object_aabb.get(id) {
                    add_box(b);
                }
            }
            // No named parts, or a floating subject whose shadow region joins the framing: the whole box too.
            if spec.subject.is_empty() || spec.preset.floor_drop > 0.0 || spec.preset.frame_below > 0.0 {
                add_box(&sb);
            }
            let (eye, target) = shot::fit_camera_points(sb, &corners, f);
            if let Some(c) = self.scene.cameras.iter_mut().find(|c| c.id == spec.camera) {
                c.position = eye.to_array();
                c.target = target.to_array();
                c.auto_frame = None;
            }
            refit = neoblender_kernel::evaluate_frame(&self.scene, ev.frame);
            &refit
        } else {
            ev
        };
        let r = shot::resolve_shot(&self.scene, ev, spec)?;
        for light in r.lights {
            if let Some(slot) = self.scene.lights.iter_mut().rev().find(|l| l.id == light.id) {
                *slot = light;
            }
        }
        let mut hidden = Vec::new();
        if let Some((mesh, mat)) = r.backdrop {
            let bid = spec.backdrop_id();
            let floor_z = mesh.aabb().min.z;
            if let Some(o) = self.scene.objects.get(&bid) {
                let key = o.mesh_id.clone();
                self.put_mesh(key, mesh);
            }
            self.scene.materials.insert(bid.clone(), mat);
            // A floor the script made would double the shot's (and fight it where they meet).
            let subject = shot::subject_box(&self.scene, ev, &spec.subject)?;
            let r_sub = subject.diagonal() * 0.5;
            let foot = (subject.max.x - subject.min.x).max(subject.max.y - subject.min.y);
            for (oid, bb) in &ev.object_aabb {
                if *oid == bid || spec.subject.contains(oid) {
                    continue;
                }
                let Some(o) = self.scene.objects.get(oid) else { continue };
                if !o.visible || o.tags.iter().any(|t| t == "backdrop") && o.collection == "shot" {
                    continue;
                }
                let flat = (bb.max.z - bb.min.z) < 0.05 * (bb.max.x - bb.min.x).max(bb.max.y - bb.min.y);
                let wide = (bb.max.x - bb.min.x).min(bb.max.y - bb.min.y) > foot;
                let at_floor = (bb.max.z - floor_z).abs() < 0.1 * r_sub.max(1e-6)
                    || (bb.max.z - subject.min.z).abs() < 0.1 * r_sub.max(1e-6);
                if flat && wide && at_floor {
                    hidden.push(oid.clone());
                }
            }
            for h in &hidden {
                if let Some(o) = self.scene.objects.get_mut(h) {
                    o.visible = false;
                }
                self.warnings.push(format!(
                    "shot(\"{}\"): hid '{h}', a floor under the subject (the shot brings its own backdrop; backdrop=\"none\" keeps yours)",
                    spec.preset.name
                ));
            }
        }
        if spec.own_camera || spec.fstop.is_some() || spec.dof_blur_px.is_some() {
            if let Some(c) = self.scene.cameras.iter_mut().find(|c| c.id == spec.camera) {
                match r.dof {
                    Some((n, focus)) => {
                        c.dof_fstop = Some(n);
                        c.dof_focus_dist = Some(focus);
                    }
                    None => {
                        c.dof_fstop = None;
                        c.dof_focus_dist = None;
                    }
                }
            }
        }
        Ok(hidden)
    }
}

impl SceneSession {
    /// The last `shot(...)` of the scene: its preset name and subject (empty = everything but floors and
    /// backdrops). `None` when the script has no shot.
    pub fn current_shot(&self) -> Option<(String, Vec<String>)> {
        self.managed_lights.iter().rev().find_map(|m| match m {
            ManagedLight::Shot { spec, .. } => Some((spec.preset.name.to_string(), spec.subject.clone())),
            _ => None,
        })
    }
}

/// "16:9", "4:5", "2.39:1" or "1.5" as width / height.
fn parse_aspect(s: &str) -> Option<f64> {
    let v = match s.split_once(':') {
        Some((w, h)) => w.trim().parse::<f64>().ok()? / h.trim().parse::<f64>().ok()?,
        None => s.trim().parse().ok()?,
    };
    (v.is_finite() && (0.2..=5.0).contains(&v)).then_some(v)
}
