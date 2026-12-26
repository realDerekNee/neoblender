//! A multi-material prototype shares one mesh per part. Place its root
//! once per position and parent identity-transform children to that root.
use super::{generation, parse_vec3_list, EvalArgs, MeshPart, SceneSession, Value, PART_TAG};
use neoblender_ir::{Mat4, Material, SceneObject, Transform};

struct SharedPart {
    name: String,
    mesh: String,
    material: String,
}

impl SceneSession {
    pub(super) fn instantiate(&mut self, mut args: EvalArgs) -> Result<Value, String> {
        // eval_args already owns the prototype. Avoid copying all its vertices again.
        let value = args
            .kw
            .remove("proto")
            .or_else(|| args.pos.first_mut().map(|v| std::mem::replace(v, Value::Unit)))
            .ok_or("inst requires a prototype mesh or object")?;
        let mut proto = self.resolve_mesh_part(value, "inst")?;
        let at = args.get(1, "at").ok_or("inst requires at=[(x,y,z), ...]")?;
        let positions = parse_vec3_list(at, "inst.at")?;
        let rots = args.kw.get("rot").map(|v| parse_vec3_list(v, "inst.rot")).transpose()?;
        let scales = args
            .kw
            .get("scale")
            .map(|v| parse_vec3_list(v, "inst.scale"))
            .transpose()?;
        let prefix = args.str_or(99, "prefix", "inst")?;
        let material = args.kw.get("mat").map(|v| v.as_str("mat")).transpose()?;
        let names = self.instance_names(args.kw.get("names"), positions.len())?;
        let pivot = args.str_or(99, "pivot", "bottom")?;
        if !matches!(pivot.as_str(), "bottom" | "origin" | "center") {
            return Err("inst.pivot expects bottom, center or origin".into());
        }
        let split = material.is_none() && proto.parts.len() > 1 && proto.tri_part.len() == proto.mesh.indices.len();
        check_size(
            &proto,
            split,
            &prefix,
            names.as_deref(),
            positions.len(),
            material.as_deref(),
        )?;
        self.inst_counter = self.inst_counter.checked_add(1).ok_or("inst: too many calls")?;
        let explicit = names.is_some();
        let ids = match names {
            Some(names) => names,
            None => {
                let mut ids = Vec::with_capacity(positions.len());
                for index in 0..positions.len() {
                    let id = format!("{}_{}_{}", prefix, self.inst_counter, index);
                    if self.scene.objects.contains_key(&id) || self.vars.contains_key(&id) {
                        return Err(format!(
                            "inst: '{id}' already exists. Choose a different prefix or pass names=[...]."
                        ));
                    }
                    ids.push(id);
                }
                ids
            }
        };
        if ids.is_empty() {
            return Ok(Value::Unit);
        }
        // A single pivot across the entire assembly preserves relative offsets.
        if pivot != "origin" {
            let bb = proto.mesh.aabb();
            if bb.is_valid() {
                let mut center = bb.center();
                if pivot == "bottom" {
                    center.z = bb.min.z;
                }
                proto.mesh.transform(&Mat4::from_translation(-center));
            }
        }
        let base = format!("inst_mesh_{}_{}", prefix, self.inst_counter);
        let parts = if split {
            let subs = proto.mesh.split_by_part(&proto.tri_part, proto.parts.len());
            drop(proto.mesh);
            proto.parts.into_iter().zip(subs).collect::<Vec<_>>()
        } else {
            let mut mat = self.resources.material(material.unwrap_or(proto.material_id));
            // Preserve the old clay appearance for an unknown override but
            // do not register the typo as a valid named material.
            if !self.scene.materials.contains_key(&mat) && !Material::is_preset(&mat) {
                self.warn(format!(
                    "inst: {}. Using studio_clay. Define the material or fix mat=.",
                    super::unknown_with_hint("material preset", &mat, Material::PRESET_NAMES)
                ));
                mat = "studio_clay".into();
            }
            vec![((String::new(), mat), proto.mesh)]
        };
        let mut shared = Vec::with_capacity(parts.len());
        for (i, ((name, material), mesh)) in parts.into_iter().enumerate() {
            let key = if i == 0 { base.clone() } else { format!("{base}:{i}") };
            if self.scene.meshes.contains_key(&key) {
                return Err(format!("inst: mesh '{key}' already exists. Choose a different prefix."));
            }
            self.put_mesh(key.clone(), mesh);
            self.scene
                .materials
                .entry(material.clone())
                .or_insert_with(|| Material::preset(&material));
            shared.push(SharedPart {
                name,
                mesh: key,
                material,
            });
        }

        // Insert every owner before picking names for children. A requested
        // owner "a_rim" must win over a child automatically named "a_rim".
        for (i, part) in shared.into_iter().enumerate() {
            for (idx, root) in ids.iter().enumerate() {
                let mut tags = proto.tags.clone();
                let (id, parent, transform) = if i == 0 {
                    if explicit {
                        self.put_var(root.clone(), Value::ObjectRef(root.clone()));
                    }
                    let transform = Transform {
                        translation: positions[idx],
                        rotation_deg: rots.as_ref().and_then(|r| r.get(idx).copied()).unwrap_or([0.0; 3]),
                        scale: scales.as_ref().and_then(|s| s.get(idx).copied()).unwrap_or([1.0; 3]),
                    };
                    (root.clone(), proto.parent.clone(), transform)
                } else {
                    tags.push(format!("{PART_TAG}{root}"));
                    (self.part_id(root, &part.name), Some(root.clone()), Transform::IDENTITY)
                };
                self.put_object(SceneObject {
                    id,
                    mesh_id: part.mesh.clone(),
                    material_id: part.material.clone(),
                    transform,
                    parent,
                    rig_attach: None,
                    visible: true,
                    collection: proto.collection.clone(),
                    tags,
                });
            }
        }
        Ok(Value::Unit)
    }
}

// Limit the position × part expansion before constructing any repeated
// strings. The mesh itself is shared. This is an estimate of object data,
// independent of the cost of subsequent summaries or rendering.
fn check_size(
    proto: &MeshPart,
    split: bool,
    prefix: &str,
    names: Option<&[String]>,
    count: usize,
    material: Option<&str>,
) -> Result<(), String> {
    let n = count as u128;
    let object = std::mem::size_of::<SceneObject>() as u128
        + 64
        + prefix.len() as u128
        + proto.collection.len() as u128
        + proto
            .tags
            .iter()
            .map(|t| t.len() as u128 + std::mem::size_of::<String>() as u128)
            .sum::<u128>();
    let roots = names.map_or_else(
        || (prefix.len() as u128 + 24) * n,
        |ids| ids.iter().map(|s| s.len() as u128).sum(),
    );
    let (parts, labels) = if split {
        (
            proto.parts.len() as u128,
            proto
                .parts
                .iter()
                .map(|(name, mat)| 2 * name.len() as u128 + mat.len() as u128)
                .sum::<u128>(),
        )
    } else {
        (1, material.unwrap_or(&proto.material_id).len() as u128)
    };
    let bytes = (object * n + 4 * roots) * parts + (labels + proto.parent.as_ref().map_or(0, |s| s.len() as u128)) * n;
    let limit = generation::limit_mib();
    if bytes > (limit as u128) << 20 {
        return Err(format!(
            "inst: {} positions × {parts} parts exceed the {limit} MiB estimated object limit. Reduce the copy count.",
            count
        ));
    }
    Ok(())
}
