//! End an object's lifetime without reclaiming a mesh still used by an instance,
//! or carrying its animation into an unrelated object with the same name.
use super::{EvalArgs, Expr, HelperUse, SceneSession, Stmt, Value, PART_TAG};
use neoblender_ir::{AnimChannel, Constraint};
use std::collections::HashSet;

#[derive(Default)]
pub(super) struct Removed {
    ids: HashSet<String>,
    meshes: HashSet<String>,
}

fn collect_ids(ids: &mut HashSet<String>, v: &Value) -> Result<(), String> {
    if let Value::List(list) = v {
        for item in list {
            ids.insert(item.as_str("delete")?);
        }
    } else {
        ids.insert(v.as_str("id")?);
    }
    Ok(())
}

impl SceneSession {
    /// Adjacent literal deletes are one operation. Expressions with calls still run in order.
    pub(super) fn exec_statements(&mut self, stmts: &[Stmt]) -> Result<(), String> {
        let mut pending = HashSet::new();
        for stmt in stmts {
            if let Stmt::Expr {
                line,
                expr: Expr::Call { name, args, .. },
            } = stmt
            {
                if name == "delete"
                    && args.len() == 1
                    && args[0].name.as_deref().is_none_or(|n| n == "id")
                    && matches!(args[0].value, Expr::Ident(_) | Expr::String(_))
                {
                    self.line = *line;
                    self.eval_expr(&args[0].value)
                        .and_then(|v| collect_ids(&mut pending, &v))
                        .map_err(|e| format!("L{line}: {e}"))?;
                    continue;
                }
            }
            if !pending.is_empty() {
                self.remove_objects(std::mem::take(&mut pending));
            }
            self.exec_stmt(stmt)?;
        }
        self.remove_objects(pending);
        Ok(())
    }

    pub(super) fn delete(&mut self, args: &EvalArgs) -> Result<Value, String> {
        let mut ids = HashSet::new();
        if let Some(v) = args.get(0, "id") {
            collect_ids(&mut ids, v)?;
        }
        self.remove_objects(ids);
        Ok(Value::Unit)
    }

    fn remove_objects(&mut self, ids: HashSet<String>) {
        let gone = self.take_objects(ids);
        self.finish_removal(gone);
    }

    /// Replacing the same logical object preserves its links, including those of
    /// part ids that reappear. Only the parts that disappear lose their bindings.
    pub(super) fn begin_replacement(&mut self, name: &str) -> Removed {
        if !self.scene.objects.contains_key(name) {
            return Removed::default();
        }
        self.take_objects(HashSet::from([name.to_owned()]))
    }

    fn take_objects(&mut self, mut ids: HashSet<String>) -> Removed {
        ids.retain(|id| self.scene.objects.contains_key(id));
        if ids.is_empty() {
            return Removed::default();
        }
        let parts: Vec<_> = self
            .scene
            .objects
            .iter()
            .filter_map(|(id, o)| {
                let parent = o.parent.as_ref()?;
                (ids.contains(parent) && o.tags.iter().any(|t| t.strip_prefix(PART_TAG) == Some(parent)))
                    .then(|| id.clone())
            })
            .collect();
        ids.extend(parts);
        let mut meshes = HashSet::new();
        for id in &ids {
            let old = self.scene.objects.remove(id).unwrap();
            self.remove_boolean(id);
            meshes.insert(old.mesh_id);
        }
        Removed { ids, meshes }
    }

    pub(super) fn finish_removal(&mut self, Removed { mut ids, mut meshes }: Removed) {
        if ids.is_empty() {
            return;
        }
        ids.retain(|id| {
            if let Some(obj) = self.scene.objects.get(id) {
                meshes.remove(&obj.mesh_id);
                false
            } else {
                true
            }
        });
        if ids.is_empty() && meshes.is_empty() {
            return;
        }
        // Sweep only meshes owned by the previous objects. Standalone assets supplied
        // by the host are independent of this edit. Invisible users count too.
        for obj in self.scene.objects.values_mut() {
            meshes.remove(&obj.mesh_id);
            if obj.parent.as_ref().is_some_and(|parent| ids.contains(parent)) {
                obj.parent = None;
            }
        }
        if !meshes.is_empty() {
            self.resources.forget_meshes(&meshes);
            for mesh in meshes {
                self.remove_mesh(&mesh);
            }
        }
        if ids.is_empty() {
            return;
        }
        for id in &ids {
            if matches!(self.vars.get(id), Some(Value::ObjectRef(v)) if v == id) {
                self.remove_var(id);
            }
            if self.scene.ray_visibility.contains_key(id) && !self.scene.lights.iter().any(|l| &l.id == id) {
                self.scene.ray_visibility.remove(id);
            }
        }
        self.supports
            .retain(|child, link| !ids.contains(child) && !ids.contains(&link.target));
        self.helpers.retain(|part, usage| {
            !ids.contains(part) && !matches!(usage, HelperUse::Base { into, .. } if ids.contains(into))
        });
        self.restyles.retain(|(id, _)| !ids.contains(id));
        self.resources.tracks.clear();
        self.scene.animations.retain(|t| {
            !ids.contains(&t.target_id)
                || !matches!(
                    t.channel,
                    AnimChannel::Translation | AnimChannel::RotationDeg | AnimChannel::Scale
                )
        });
        self.scene.constraints.retain(|c| match c {
            Constraint::LookAt {
                object_id, target_id, ..
            }
            | Constraint::CopyLocation {
                object_id, target_id, ..
            }
            | Constraint::CopyRotation {
                object_id, target_id, ..
            } => !ids.contains(object_id) && !ids.contains(target_id),
            Constraint::LimitLocation { object_id, .. } => !ids.contains(object_id),
            Constraint::BoneLimitRotation { .. } | Constraint::IkPoleTarget { .. } => true,
        });
        // Expectations and managed light targets remain declarations: verification
        // must continue to report missing subjects rather than silently forgetting them.
    }
}
