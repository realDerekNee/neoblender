//! Rig declaration and binding checks performed as part of a DSL transaction.
use super::SceneSession;
use neoblender_ir::{Bone, Rig};
use neoblender_kernel::compute_auto_skin_weights;
use std::collections::HashMap;

/// FK and IK update parents before children. Preserve the authored order
/// when possible, resolving explicit forward references without recursion.
fn parent_first(bones: &mut Vec<Bone>) -> Result<(), String> {
    let mut names = HashMap::with_capacity(bones.len());
    for (i, bone) in bones.iter().enumerate() {
        if names.insert(bone.name.as_str(), i).is_some() {
            return Err(format!("duplicate bone '{}'", bone.name));
        }
    }
    let mut parent = Vec::with_capacity(bones.len());
    for bone in bones.iter() {
        let index = match &bone.parent {
            Some(p) => Some(
                *names
                    .get(p.as_str())
                    .ok_or_else(|| format!("parent bone '{p}' of '{}' not found", bone.name))?,
            ),
            None => None,
        };
        parent.push(index);
    }
    if parent.iter().enumerate().all(|(i, p)| p.is_none_or(|p| p < i)) {
        return Ok(());
    }

    let mut state = vec![0; bones.len()];
    let mut chain = Vec::new();
    let mut order = Vec::with_capacity(bones.len());
    for start in 0..bones.len() {
        let mut next = Some(start);
        while let Some(i) = next {
            match state[i] {
                2 => break,
                1 => return Err(format!("cycle in bone parents at '{}'", bones[i].name)),
                _ => {}
            }
            state[i] = 1;
            chain.push(i);
            next = parent[i];
        }
        for i in chain.drain(..).rev() {
            state[i] = 2;
            order.push(i);
        }
    }
    *bones = order.into_iter().map(|i| bones[i].clone()).collect();
    Ok(())
}

impl SceneSession {
    pub(super) fn register_rig(&mut self, mut rig: Rig) -> Result<(), String> {
        parent_first(&mut rig.bones).map_err(|e| format!("L{}: rig '{}': {e}", self.line, rig.id))?;
        // A declared mesh may precede its rig or survive an edit to its rest
        // pose. Rebind in both cases, before a later camera or check runs.
        for obj in self.scene.objects.values() {
            let Some(attach) = &obj.rig_attach else { continue };
            if attach.rig_id != rig.id || attach.bone_name.is_some() {
                continue;
            }
            if let Some(mesh) = self.scene.meshes.get_mut(&obj.mesh_id) {
                if !rig.bones.is_empty() && !mesh.positions.is_empty() {
                    self.edits.before_rebind(&obj.mesh_id, mesh);
                    compute_auto_skin_weights(mesh, &rig);
                }
            }
        }
        self.scene.rigs.insert(rig.id.clone(), rig);
        Ok(())
    }
}

/// Validate limits at the call site so an inverted interval fails before
/// the editor commits the scene, even if no pose is requested yet.
pub(super) fn check_limits(kind: &str, min: [f64; 3], max: [f64; 3]) -> Result<(), String> {
    for (i, axis) in ["x", "y", "z"].iter().enumerate() {
        if !min[i].is_finite() || !max[i].is_finite() || min[i] > max[i] {
            return Err(format!(
                "{kind}: {axis} limits need finite min <= max, got {} and {}",
                min[i], max[i]
            ));
        }
    }
    Ok(())
}
