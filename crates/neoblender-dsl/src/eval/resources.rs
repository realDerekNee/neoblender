//! Share the assets of independently named parts without sharing their transforms or edits.
use super::{images, unknown_with_hint, EvalArgs, Expr, MeshPart, SceneSession, Stmt, Value};
use neoblender_ir::{Material, ProceduralTex, TriMesh, Vec3};
use std::collections::HashMap;

fn pure(expr: &Expr) -> bool {
    match expr {
        Expr::Number(_) | Expr::Bool(_) | Expr::String(_) | Expr::Ident(_) | Expr::Color(_) => true,
        Expr::List(xs) | Expr::Tuple(xs) => xs.iter().all(pure),
        Expr::Neg(e) => pure(e),
        Expr::BinOp(l, _, r) | Expr::Range(l, r) => pure(l) && pure(r),
        Expr::Call { .. } | Expr::Pipe { .. } => false,
    }
}

/// Only expressions with no nested calls may borrow the live geometry during a transaction.
/// New verbs and unknown syntax fall back to the ordinary full rollback path.
pub(super) fn appearance_only(stmts: &[Stmt]) -> bool {
    stmts.iter().all(|s| {
        matches!(s, Stmt::Expr { expr: Expr::Call { name, args, .. }, .. }
            if matches!(name.as_str(), "set_material" | "cam" | "camera" | "light_sun" |
                "light_area" | "light_point" | "light_spot" | "light_rig" | "look" | "env")
                && args.iter().all(|a| pure(&a.value))
                && (name != "set_material" || !args.iter().any(|a| a.name.as_deref().is_some_and(images::changes_uvs))))
    })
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

#[derive(Debug, Default, Clone)]
pub(super) struct Resources {
    // Valid while evaluating one script. The public Scene can change between calls.
    primitives: HashMap<Recipe, (String, Vec3)>,
    // Narrow candidates by color and surface properties, always verify the entire Material.
    custom: HashMap<(String, [u32; 3], u32, u32), Vec<String>>,
    aliases: HashMap<String, String>,
    pictures: images::Pictures,
}

impl Resources {
    pub(super) fn finish(&mut self) {
        self.primitives.clear();
        self.pictures.finish();
    }

    pub(super) fn forget_mesh(&mut self, key: &str) {
        self.primitives.retain(|_, (mid, _)| mid != key);
    }

    pub(super) fn forget_meshes(&mut self, keys: &std::collections::HashSet<String>) {
        self.primitives.retain(|_, (mid, _)| !keys.contains(mid));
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
        let cached = self.resources.primitives.get(&key).cloned();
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
            self.resources.primitives.insert(key, (mesh_id.clone(), pivot));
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
            && self.scene.objects.values().any(|o| o.id != id && o.mesh_id == key)
        {
            // A colon cannot occur in an ordinary DSL identifier.
            suffix += 1;
            key = format!("mesh:{id}:{suffix}");
        }
        if self.scene.meshes.contains_key(&key) {
            self.resources.forget_mesh(&key);
        }
        self.scene.meshes.insert(key.clone(), mesh);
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
                    if self.scene.objects.values().any(|o| o.id != id && o.mesh_id == key) {
                        let mut copy = mesh.clone();
                        copy.uvs = uvs;
                        let private = self.store_mesh(id, copy);
                        self.scene.objects.get_mut(id).unwrap().mesh_id = private;
                    } else {
                        self.resources.forget_mesh(&key);
                        self.scene.meshes.get_mut(&key).unwrap().uvs = uvs;
                    }
                }
            }
        }
        self.scene.objects.get_mut(id).unwrap().material_id = material;
        Ok(())
    }

    pub(super) fn material_binding(&mut self, a: &EvalArgs, keep_alias: bool) -> Result<String, String> {
        let preset_name = a.str_or(0, "name", "studio_clay")?;
        let source = self.resources.material(preset_name.clone());
        let mut mat = self
            .scene
            .materials
            .get(&source)
            .cloned()
            .unwrap_or_else(|| Material::preset(&preset_name));

        let mut customized = false;
        if let Some(v) = a.kw.get("base_color").or_else(|| a.kw.get("color")) {
            mat.base_color = v.as_color("color")?;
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
        if let Some(tv) = a.kw.get("tex") {
            let tname = tv.as_str("tex")?;
            let sc = a.f64_or(99, "scale", 4.0)? as f32;
            let c2 =
                a.kw.get("color2")
                    .map(|v| v.as_color("color2"))
                    .transpose()?
                    .unwrap_or([
                        mat.base_color[0] * 0.45,
                        mat.base_color[1] * 0.45,
                        mat.base_color[2] * 0.45,
                    ]);
            mat.procedural = match tname.to_ascii_lowercase().as_str() {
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
                _ => ProceduralTex::None,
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
