//! Keep the placement of a stack through edits in a DSL session. The IR gets ordinary object
//! transforms, not a new hierarchy or per-frame constraint. This keeps every exporter in sync.
use super::{MeshPart, SceneSession, Value};
use neoblender_ir::{AnimChannel, Vec3};
use std::collections::BTreeMap;

#[derive(Clone, Debug)]
pub(super) struct Support {
    pub(super) target: String,
    center: bool,
}

impl SceneSession {
    /// Named support and whether this link follows horizontal edits, if bound.
    pub fn placement_support(&self, id: &str) -> Option<(&str, bool)> {
        self.supports.get(id).map(|s| (s.target.as_str(), s.center))
    }

    /// Parent/rig coordinates and anonymous targets keep the original one-shot placement.
    pub(super) fn support(&self, value: &Value, center: bool) -> Option<Support> {
        let (Value::ObjectRef(id) | Value::String(id)) = value else {
            return None;
        };
        let target = self.scene.objects.get(id)?;
        (id != "all" && target.parent.is_none() && target.rig_attach.is_none()).then(|| Support {
            target: id.clone(),
            center,
        })
    }

    /// Detach only immediate neighbours. The sub-stack on each former child stays together.
    pub(super) fn unlink_supports(&mut self, name: &str) {
        self.supports.retain(|child, link| child != name && link.target != name);
    }

    fn top_anchor(&self, name: &str) -> Result<Vec3, String> {
        let bounds = self.resolve_aabb(&Value::ObjectRef(name.to_string()), "on")?;
        if !bounds.is_valid() {
            return Err(format!("L{}: on(): support '{name}' has empty bounds", self.line));
        }
        let center = bounds.center();
        Ok(Vec3::new(center.x, center.y, bounds.max.z))
    }

    /// Publish the edited mesh and move its dependants before the next statement reads any of
    /// them, including camera, lighting and animation calls in this same evaluation.
    pub(super) fn register_placed(&mut self, name: &str, part: MeshPart) -> Result<(), String> {
        if part.parent.is_some() || part.rig_attach.is_some() {
            self.unlink_supports(name);
            self.register_mesh_object(name, part);
            return Ok(());
        }
        if let Some(link) = &part.support {
            let mut next = Some(link);
            while let Some(edge) = next {
                if edge.target == name {
                    return Err(format!(
                        "L{}: on(): placing '{name}' on '{}' creates a cycle; use follow=false for one-shot placement",
                        self.line, link.target
                    ));
                }
                next = self.supports.get(&edge.target);
            }
            self.supports.insert(name.to_string(), link.clone());
        } else {
            self.supports.remove(name);
        }

        // Only a replacement of a current support needs bounds or propagation.
        let old_top = (self.scene.objects.contains_key(name) && self.supports.values().any(|s| s.target == name))
            .then(|| self.top_anchor(name))
            .transpose()?;
        self.register_mesh_object(name, part);
        if let Some(old) = old_top {
            let delta = self.top_anchor(name)? - old;
            if delta != Vec3::ZERO {
                self.shift_stack(name, delta);
            }
        }
        Ok(())
    }

    /// Translate by the change in the support's anchor. Explicit offsets, including a changed
    /// gap, are preserved. A center=false edge passes only vertical motion to its sub-stack.
    fn shift_stack(&mut self, name: &str, delta: Vec3) {
        let mut children: BTreeMap<&str, Vec<(&str, bool)>> = BTreeMap::new();
        for (child, link) in &self.supports {
            children.entry(&link.target).or_default().push((child, link.center));
        }
        let mut moved = BTreeMap::new();
        let mut pending = vec![(name, delta)];
        while let Some((id, d)) = pending.pop() {
            let Some(dependants) = children.get(id) else { continue };
            for &(child, center) in dependants {
                let offset = if center { d } else { Vec3::new(0.0, 0.0, d.z) };
                if offset == Vec3::ZERO {
                    continue;
                }
                let Some(obj) = self.scene.objects.get_mut(child) else {
                    continue;
                };
                let pos = &mut obj.transform.translation;
                *pos = (Vec3::from_array(*pos) + offset).to_array();
                if !self.scene.animations.is_empty() {
                    moved.insert(child, offset);
                }
                pending.push((child, offset));
            }
        }
        // Translation tracks contain absolute positions. Shift the whole path with the rest pose,
        // scanning the animation list once even when the edit moves a large group of objects.
        for track in &mut self.scene.animations {
            if track.channel == AnimChannel::Translation {
                if let Some(offset) = moved.get(track.target_id.as_str()) {
                    for key in &mut track.keyframes {
                        key.value = (Vec3::from_array(key.value) + *offset).to_array();
                    }
                }
            }
        }
    }
}
