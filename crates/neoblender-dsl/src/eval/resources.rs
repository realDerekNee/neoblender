//! Share the assets of independently named parts without sharing their transforms or edits.
use super::{images, unknown_with_hint, EvalArgs, Expr, MeshPart, SceneSession, Value};
use neoblender_ir::{Material, ProceduralTex, TriMesh, Vec3};
use std::collections::HashMap;

fn secondary_color(texture: &mut ProceduralTex) -> Option<&mut [f32; 3]> {
    match texture {
        ProceduralTex::Noise { color2, .. }
        | ProceduralTex::Checker { color2, .. }
        | ProceduralTex::WoodGrain { color2, .. }
        | ProceduralTex::Marble { color2, .. } => Some(color2),
        _ => None,
    }
}

/// Keep the texture's per-channel contrast when tinting a preset or a shot copy.
pub(super) fn tint_material(mat: &mut Material, color: [f32; 3]) {
    if let Some(second) = secondary_color(&mut mat.procedural) {
        for i in 0..3 {
            second[i] = (color[i] * second[i] / mat.base_color[i].max(1e-4)).clamp(0.0, 1.0);
        }
    }
    mat.base_color = color;
}

fn pure(expr: &Expr) -> bool {
    match expr {
        Expr::Number(_) | Expr::Bool(_) | Expr::String(_) | Expr::Ident(_) | Expr::Color(_) => true,
        Expr::List(xs) | Expr::Tuple(xs) => xs.iter().all(pure),
        Expr::Neg(e) => pure(e),
        Expr::BinOp(l, _, r) | Expr::Range(l, r) => pure(l) && pure(r),
        Expr::Call { .. } | Expr::Pipe { .. } => false,
    }
}

// The literal primitive recipe is an exact key. Neither rounded content hashes nor position
// tolerances can distinguish very small details, custom normals or different UVs.
#[derive(Debug, Clone, Hash, PartialEq, Eq)]
struct Recipe {
    kind: String,
    args: Vec<(Option<String>, u64)>,
    ground: bool,
    projection: Option<images::Projection>,
}

#[derive(Debug, Clone)]
struct Primitive {
    mesh: String,
    pivot: Vec3,
    revision: usize,
}

#[derive(Debug, Default, Clone)]
pub(super) struct Resources {
    // Valid while evaluating one script. The public Scene can change between calls.
    primitives: HashMap<Recipe, Primitive>,
    revisions: HashMap<String, usize>,
    pub(super) tracks: super::tracks::Index,
    pub(super) relations: super::relations::Relations,
    // Narrow candidates by color and surface properties, always verify the entire Material.
    custom: HashMap<(String, [u32; 3], u32, u32), Vec<String>>,
    aliases: HashMap<String, String>,
    pictures: images::Pictures,
}

impl Resources {
    pub(super) fn finish(&mut self) {
        self.primitives.clear();
        self.revisions.clear();
        self.tracks.clear();
        self.relations = Default::default();
        self.pictures.finish();
    }

    // Replacing a mesh invalidates any recipe that referred to the old
    // value, even when the same name is deleted and reused in one script.
    // Tag the change once instead of walking all cached recipes per edit.
    pub(super) fn forget_mesh(&mut self, key: &str) {
        if !self.primitives.is_empty() {
            *self.revisions.entry(key.to_owned()).or_default() += 1;
        }
    }

    fn revision(&self, key: &str) -> usize {
        self.revisions.get(key).copied().unwrap_or_default()
    }

    fn primitive(&self, key: &Recipe) -> Option<(String, Vec3)> {
        let cached = self.primitives.get(key)?;
        (cached.revision == self.revision(&cached.mesh)).then(|| (cached.mesh.clone(), cached.pivot))
    }

    pub(super) fn material(&self, name: String) -> String {
        self.aliases.get(&name).cloned().unwrap_or(name)
    }
}

impl EvalArgs {
    pub(super) fn translation(&self) -> Result<[f64; 3], String> {
        if self.pos.len() == 3 {
            Ok([
                self.f64_or(0, "x", 0.0)?,
                self.f64_or(1, "y", 0.0)?,
                self.f64_or(2, "z", 0.0)?,
            ])
        } else if let Some(tv) = self.get(0, "offset").or_else(|| self.kw.get("pos")) {
            tv.as_vec3("move")
        } else {
            Ok([
                self.f64_or(99, "x", 0.0)?,
                self.f64_or(99, "y", 0.0)?,
                self.f64_or(99, "z", 0.0)?,
            ])
        }
    }
}

impl SceneSession {
    pub(super) fn instance_names(&self, names: Option<&Value>, count: usize) -> Result<Option<Vec<String>>, String> {
        let Some(value) = names else { return Ok(None) };
        let Value::List(ids) = value else {
            return Err("inst.names expects a list of object names".into());
        };
        if ids.len() != count {
            return Err("inst.names needs exactly one name per position".into());
        }
        let mut seen = std::collections::HashSet::new();
        let mut result = Vec::with_capacity(count);
        for value in ids {
            let id = value.as_str("inst.names")?;
            if id.trim().is_empty()
                || id.starts_with('_')
                || !seen.insert(id.clone())
                || self.scene.objects.contains_key(&id)
                || self.vars.contains_key(&id)
            {
                return Err(format!("inst.names requires unique, unused object names, got '{id}'"));
            }
            result.push(id);
        }
        Ok(Some(result))
    }

    /// A plain primitive followed only by placement and metadata can reuse the local mesh.
    /// Bake every other operation as before, including rotations, skinning and Boolean modifiers.
    pub(super) fn register_primitive(&mut self, id: &str, expr: &Expr) -> Result<bool, String> {
        if self.scene.objects.contains_key(id) {
            return Ok(false);
        }
        let mut steps = Vec::new();
        let mut root = expr;
        let mut ground = false;
        while let Expr::Pipe { lhs, op_name, args, .. } = root {
            match op_name.as_str() {
                "mat" | "material" | "parent" | "tag" | "collection" | "move" | "translate" => {}
                "ground" if matches!(**lhs, Expr::Call { .. }) && args.is_empty() => ground = true,
                _ => return Ok(false),
            }
            if !args.iter().all(|a| pure(&a.value)) {
                return Ok(false);
            }
            steps.push((op_name.as_str(), args));
            root = lhs;
        }
        let Expr::Call { name, args, .. } = root else {
            return Ok(false);
        };
        if !matches!(
            name.as_str(),
            "cube" | "box" | "sphere" | "torus" | "cyl" | "cylinder" | "cone" | "frustum" | "prism" | "capsule"
        ) {
            return Ok(false);
        }
        let mut numbers = Vec::with_capacity(args.len());
        for a in args {
            let Expr::Number(n) = a.value else { return Ok(false) };
            numbers.push((a.name.clone(), n.to_bits()));
        }
        // Bind pictures once, even on a hit. These primitives all start with box UVs.
        // Moving the primitive does not change the local projection. An explicit later
        // projection replaces an earlier one, while a plain colour keeps its coordinates.
        let mut material = None;
        let mut projection = None;
        for (op, raw) in steps.iter().rev() {
            if matches!(*op, "mat" | "material") {
                let a = self.eval_args(raw)?;
                let id = self.material_binding(&a, true)?;
                projection = images::projection(&self.scene.materials[&id], &a, true)?.or(projection);
                material = Some(id);
            }
        }
        let key = Recipe {
            kind: name.clone(),
            args: numbers,
            ground,
            projection,
        };
        let cached = self.resources.primitive(&key);
        let mut part = if cached.is_some() {
            MeshPart::from_mesh(TriMesh::default())
        } else {
            let Value::Mesh(p) = self.eval_call(name, args)? else {
                unreachable!()
            };
            p
        };
        if let Some(id) = material {
            part.material_id = id;
        }
        let mut shift = Vec3::ZERO;
        for (op, args) in steps.into_iter().rev() {
            if matches!(op, "mat" | "material") {
                continue;
            }
            if matches!(op, "move" | "translate") {
                shift = shift + Vec3::from_array(self.eval_args(args)?.translation()?);
            } else if op != "ground" || cached.is_none() {
                let Value::Mesh(p) = self.eval_pipe(Value::Mesh(part), op, args)? else {
                    unreachable!()
                };
                part = p;
            }
        }
        let (mesh_id, pivot) = if let Some(cached) = cached {
            cached
        } else {
            if let Some(projection) = projection {
                part.mesh.uvs = images::projected_uvs(&part.mesh, projection);
            }
            let bb = part.mesh.aabb();
            let pivot = if bb.is_valid() {
                Vec3::new(bb.center().x, bb.center().y, bb.min.z)
            } else {
                Vec3::ZERO
            };
            part.mesh.transform(&neoblender_ir::Mat4::from_translation(-pivot));
            let mesh_id = self.store_mesh(id, std::mem::take(&mut part.mesh));
            let value = Primitive {
                mesh: mesh_id.clone(),
                pivot,
                revision: self.resources.revision(&mesh_id),
            };
            self.resources.primitives.insert(key, value);
            (mesh_id, pivot)
        };
        self.publish_object(id, &part, mesh_id, (pivot + shift).to_array());
        Ok(true)
    }

    /// An edit to the first of a group of instances must leave its peers' mesh untouched.
    pub(super) fn store_mesh(&mut self, id: &str, mesh: TriMesh) -> String {
        let mut key = format!("mesh_{id}");
        let mut suffix = 0;
        while self.scene.meshes.contains_key(&key)
            && self.resources.relations.shared(&self.scene.objects, &key, Some(id))
        {
            // A colon cannot occur in an ordinary DSL identifier.
            suffix += 1;
            key = format!("mesh:{id}:{suffix}");
        }
        self.put_mesh(key.clone(), mesh);
        key
    }

    fn intern_material(&mut self, base: &str, mat: &mut Material, keep_alias: bool) -> String {
        let key = (
            base.to_owned(),
            mat.base_color.map(f32::to_bits),
            mat.roughness.to_bits(),
            mat.metallic.to_bits(),
        );
        let candidates = self.resources.custom.entry(key).or_default();
        let existing = candidates.iter().find(|id| {
            mat.name.clone_from(id);
            self.scene.materials.get(*id) == Some(mat)
        });
        // The mat pipe historically allocated one name per customization. Keep those
        // names usable in subsequent calls. In-place edits need no aliases on cache hits.
        if let Some(id) = existing.filter(|_| !keep_alias) {
            return id.clone();
        }
        let name = loop {
            self.mat_counter += 1;
            let name = format!("{base}_{}", self.mat_counter);
            if !self.scene.materials.contains_key(&name) && !self.resources.aliases.contains_key(&name) {
                break name;
            }
        };
        if let Some(id) = existing {
            self.resources.aliases.insert(name, id.clone());
            return id.clone();
        }
        mat.name.clone_from(&name);
        candidates.push(name.clone());
        name
    }

    /// Change only the requested object's binding. The material pipe normally re-registers
    /// the entire mesh, which would also bake transforms and reset visibility on an instance.
    pub(super) fn set_material(&mut self, mut args: EvalArgs) -> Result<Value, String> {
        if args.pos.is_empty() || (args.pos.len() == 1 && args.kw.is_empty()) {
            return Err("use set_material(object, \"preset\", ...)".into());
        }
        let id = args.pos.remove(0).as_str("set_material object")?;
        self.rebind_material(&id, &args)?;
        Ok(Value::Unit)
    }

    pub(super) fn rebind_material(&mut self, id: &str, args: &EvalArgs) -> Result<(), String> {
        let material = self.material_binding(args, false)?;
        let obj = self
            .scene
            .objects
            .get(id)
            .ok_or_else(|| format!("set_material: object '{id}' not found"))?;
        // A named material alone keeps the target's coordinates, including imported UVs.
        // Explicit pictures and projections can change those coordinates. Detach only
        // the selected instance, and only if the computed coordinates actually differ.
        if args.kw.keys().any(|k| images::changes_uvs(k)) {
            let key = obj.mesh_id.clone();
            let mesh = self
                .scene
                .meshes
                .get(&key)
                .ok_or_else(|| format!("no mesh on '{id}'"))?;
            let has_uvs = mesh.uvs.len() == mesh.positions.len();
            if let Some(mode) = images::projection(&self.scene.materials[&material], args, has_uvs)? {
                let uvs = images::projected_uvs(mesh, mode);
                if uvs != mesh.uvs {
                    if self.resources.relations.shared(&self.scene.objects, &key, Some(id)) {
                        let mut copy = mesh.clone();
                        copy.uvs = uvs;
                        let private = self.store_mesh(id, copy);
                        self.change_mesh(id, private);
                    } else {
                        self.put_uvs(&key, uvs);
                    }
                }
            }
        }
        self.scene.objects.get_mut(id).unwrap().material_id = material;
        Ok(())
    }

    pub(super) fn material_binding(&mut self, a: &EvalArgs, keep_alias: bool) -> Result<String, String> {
        // Unknown map slots already get a dedicated error in Pictures::bind.
        // Preserve existing scenes that used extra metadata, but surface dropped edits.
        const FIELDS: &[&str] = &[
            "name",
            "color",
            "base_color",
            "metallic",
            "roughness",
            "anisotropy",
            "anisotropic",
            "ior",
            "transmission_weight",
            "transmission",
            "coat_weight",
            "clearcoat",
            "coat_roughness",
            "clearcoat_roughness",
            "bump",
            "emission_color",
            "emission",
            "emission_strength",
            "alpha",
            "tex",
            "scale",
            "color2",
            "amount",
            "image",
            "normal_scale",
            "ao_strength",
            "alpha_cutoff",
            "alpha_mode",
            "wrap",
            "flip_y",
            "project",
        ];
        if let Some(k) =
            a.kw.keys()
                .filter(|k| !k.ends_with("_map") && !FIELDS.contains(&k.as_str()))
                .min()
        {
            self.warn(format!(
                "material: {}. Ignored. Try mat(\"matte_plastic\", color=#347b82, roughness=0.4)",
                unknown_with_hint("argument", k, FIELDS)
            ));
        }
        // Normalize the shorthand before texture binding so an explicit tint
        // is preserved when a base color map supplies the rest of the color.
        if let Some(v) = a
            .pos
            .first()
            .filter(|v| matches!(v, Value::Color(_)) || matches!(v, Value::String(s) if s.starts_with('#')))
        {
            if a.kw.contains_key("color") || a.kw.contains_key("base_color") || a.kw.contains_key("name") {
                return Err("material: give one color, e.g. mat(#347b82) or mat(\"gold\", color=#347b82)".into());
            }
            let mut normalized = EvalArgs {
                pos: vec![Value::String("matte_plastic".into())],
                kw: a.kw.clone(),
            };
            normalized.kw.insert("color".into(), v.clone());
            return self.material_binding(&normalized, keep_alias);
        }
        let preset_name = a.str_or(0, "name", "studio_clay")?;
        let source = self.resources.material(preset_name.clone());
        let existing = self.scene.materials.get(&source);
        let mut mat = existing.cloned().unwrap_or_else(|| Material::preset(&preset_name));
        let texture_override = a.kw.get("tex");
        let inherited_pair = texture_override.is_none() && secondary_color(&mut mat.procedural).is_some();
        let color2 =
            a.kw.get("color2")
                .filter(|_| inherited_pair || texture_override.is_some())
                .map(|v| v.as_color("color2"))
                .transpose()?;
        // Only a built-in palette has an implicit second colour. Named materials may
        // have an independently authored colour, even if they shadow a preset.
        let preset_palette =
            inherited_pair && Material::is_preset(&source) && existing.is_none_or(|m| *m == Material::preset(&source));

        let mut customized = false;
        if let Some(v) = a.kw.get("base_color").or_else(|| a.kw.get("color")) {
            let color = v.as_color("color")?;
            if preset_palette && color2.is_none() {
                tint_material(&mut mat, color);
            } else {
                mat.base_color = color;
            }
            customized = true;
        }
        if let Some(v) = a.kw.get("metallic") {
            mat.metallic = v.as_f64("metallic")? as f32;
            customized = true;
        }
        if let Some(v) = a.kw.get("roughness") {
            mat.roughness = v.as_f64("roughness")? as f32;
            customized = true;
        }
        if let Some(v) = a.kw.get("anisotropy").or_else(|| a.kw.get("anisotropic")) {
            mat.anisotropic = v.as_f64("anisotropy")?.clamp(0.0, 1.0) as f32;
            customized = true;
        }
        if let Some(v) = a.kw.get("ior") {
            mat.ior = v.as_f64("ior")? as f32;
            customized = true;
        }
        if let Some(v) = a.kw.get("transmission_weight").or_else(|| a.kw.get("transmission")) {
            mat.transmission = v.as_f64("transmission")? as f32;
            customized = true;
        }
        if let Some(v) = a.kw.get("coat_weight").or_else(|| a.kw.get("clearcoat")) {
            mat.clearcoat = v.as_f64("clearcoat")? as f32;
            customized = true;
        }
        if let Some(v) = a.kw.get("coat_roughness").or_else(|| a.kw.get("clearcoat_roughness")) {
            mat.clearcoat_roughness = v.as_f64("coat_roughness")? as f32;
            customized = true;
        }
        if let Some(v) = a.kw.get("bump") {
            // Strength of the texture's bump (tex=...); 0 keeps the pattern in the colour only.
            mat.bump_strength = Some(v.as_f64("bump")?.clamp(0.0, 1.0) as f32);
            customized = true;
        }
        if let Some(v) = a.kw.get("emission_color").or_else(|| a.kw.get("emission")) {
            mat.emission = v.as_color("emission")?;
            if mat.emission_strength == 0.0 {
                mat.emission_strength = 4.0;
            }
            customized = true;
        }
        if let Some(v) = a.kw.get("emission_strength") {
            mat.emission_strength = v.as_f64("emission_strength")? as f32;
            customized = true;
        }
        if let Some(v) = a.kw.get("alpha") {
            mat.alpha = v.as_f64("alpha")? as f32;
            customized = true;
        }
        customized |= self.resources.pictures.bind(&mut mat, a, &self.scene.images)?;
        if let Some(tv) = texture_override {
            let tname = tv.as_str("tex")?;
            let sc = a.f64_or(99, "scale", 4.0)? as f32;
            let c2 = mat.base_color.map(|v| v * 0.45);
            let texture = tname.to_ascii_lowercase();
            mat.procedural = match texture.as_str() {
                "noise" => ProceduralTex::Noise {
                    scale: sc,
                    detail: 4.0,
                    color2: c2,
                },
                "checker" => ProceduralTex::Checker { scale: sc, color2: c2 },
                "wood" | "wood_grain" => ProceduralTex::WoodGrain {
                    scale: sc,
                    ring_scale: 12.0,
                    color2: c2,
                },
                "marble" => ProceduralTex::Marble { scale: sc, color2: c2 },
                "brushed" | "brushed_metal" => ProceduralTex::BrushedMetal {
                    scale: sc * 8.0,
                    strength: 0.15,
                },
                // Frosted glass / bead-blasted grain: cells of 1/scale, colour +-amount around the base.
                "grain" | "frost" => ProceduralTex::Grain {
                    scale: sc,
                    amount: a.f64_or(99, "amount", 0.05)?.clamp(0.0, 0.5) as f32,
                },
                "none" => ProceduralTex::None,
                _ => {
                    let available = &[
                        "noise",
                        "checker",
                        "wood",
                        "wood_grain",
                        "marble",
                        "brushed",
                        "brushed_metal",
                        "grain",
                        "frost",
                        "none",
                    ];
                    self.warn(format!(
                        "material: {}. Texture disabled. Use tex=\"wood\" or tex=\"none\"",
                        unknown_with_hint("texture", &tname, available)
                    ));
                    ProceduralTex::None
                }
            };
            customized = true;
        } else if let Some(sc_v) = a.kw.get("scale") {
            let sc = sc_v.as_f64("scale")? as f32;
            match &mut mat.procedural {
                ProceduralTex::Noise { scale, .. }
                | ProceduralTex::Checker { scale, .. }
                | ProceduralTex::WoodGrain { scale, .. }
                | ProceduralTex::Marble { scale, .. }
                | ProceduralTex::BrushedMetal { scale, .. }
                | ProceduralTex::Grain { scale, .. } => {
                    *scale = sc;
                    customized = true;
                }
                ProceduralTex::None => {}
            }
        }

        // Apply contrast once, after selecting a fresh palette. A recurring restyle
        // of a named material must not compound an earlier contrast adjustment.
        if let Some(second) = secondary_color(&mut mat.procedural) {
            if let Some(value) = color2 {
                *second = value;
                customized = true;
            }
            let fresh = preset_palette || texture_override.is_some() || color2.is_some();
            if let Some(value) = a.kw.get("amount").filter(|_| fresh) {
                let amount = value.as_f64("amount")?;
                if !(0.0..=1.0).contains(&amount) {
                    return Err("material: amount=0..1 controls texture color contrast. Try amount=0.15, bump=0 for subtle grain".into());
                }
                for (channel, base) in second.iter_mut().zip(mat.base_color) {
                    *channel = base + (*channel - base) * amount as f32;
                }
                customized = true;
            }
        }

        // An unknown name with no parameters used to fall back to clay silently.
        if !customized && !self.scene.materials.contains_key(&source) && !Material::is_preset(&preset_name) {
            return Err(format!(
                        "{}; use a preset from SKILL.md, or add base_color=/metallic=/roughness=... to define a custom material",
                        unknown_with_hint("material preset", &preset_name, Material::PRESET_NAMES)
                    ));
        }
        let final_name = if customized {
            self.intern_material(&preset_name, &mut mat, keep_alias)
        } else {
            source
        };
        self.scene.materials.entry(final_name.clone()).or_insert(mat);
        Ok(final_name)
    }
}
