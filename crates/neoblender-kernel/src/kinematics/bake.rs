//! Dense, per-rig IK baking for joint animation exports.
use super::{
    quat_conjugate, quat_to_euler_xyz_deg,
    rig::{RigInputs, RigSolver},
};
use neoblender_ir::{AnimChannel, AnimTrack, Constraint, Easing, Keyframe, Quat, Rig, Scene, Timeline};
use std::borrow::Cow;

/// Prepare a native glTF export or device estimate. Check the dense sample
/// count before copying assets, allocating keys or evaluating a single pose.
pub fn try_scene_for_glb(scene: &Scene) -> Result<Cow<'_, Scene>, String> {
    let ids = scene.ik_bake_rigs()?;
    if ids.is_empty() {
        return Ok(Cow::Borrowed(scene));
    }

    let mut inputs = RigInputs::new(&scene.constraints);
    for track in &scene.animations {
        inputs.add(track);
    }
    let mut baked = scene.clone();
    baked.animations.retain(|t| {
        !ids.contains(t.target_id.as_str())
            || !matches!(t.channel, AnimChannel::IkTarget { .. } | AnimChannel::BoneRotDeg { .. })
    });
    // The final rotations already include FK limits followed by IK. Applying
    // limits to those keys again would clamp the solved pose on read-back.
    baked.constraints.retain(|c| match c {
        Constraint::BoneLimitRotation { rig_id, .. } | Constraint::IkPoleTarget { rig_id, .. } => {
            !ids.contains(rig_id.as_str())
        }
        _ => true,
    });
    for id in ids {
        bake_rig(id, &scene.rigs[id], &scene.timeline, &inputs, &mut baked.animations)?;
    }
    Ok(Cow::Owned(baked))
}

/// Convenience for trusted scenes. Returns the original scene with its IK
/// intact when the clip cannot be baked. Use [`try_scene_for_glb`] for
/// diagnostics or when exporting user-authored input.
pub fn scene_for_glb(scene: &Scene) -> Cow<'_, Scene> {
    try_scene_for_glb(scene).unwrap_or(Cow::Borrowed(scene))
}

/// Bake IK targets into per-frame joint rotations. Returns an unchanged
/// copy for scenes without IK or outside the dense bake budget. For a
/// checked owned scene use `try_scene_for_glb(scene)?.into_owned()`.
pub fn bake_ik_to_bone_tracks(scene: &Scene) -> Scene {
    scene_for_glb(scene).into_owned()
}

fn bake_rig(
    id: &str,
    rig: &Rig,
    timeline: &Timeline,
    inputs: &RigInputs<'_>,
    out: &mut Vec<AnimTrack>,
) -> Result<(), String> {
    let mut solver = RigSolver::new(rig, inputs);
    let mut rotations = vec![Quat::IDENTITY; rig.bones.len()];
    let rig_rot = Quat::from_euler_xyz_deg(rig.origin.rotation_deg).normalized();
    let inv = quat_conjugate(rig_rot);
    let mut channels = Vec::with_capacity(rig.bones.len());
    for bone in &rig.bones {
        let mut keys: Vec<Keyframe> = Vec::new();
        keys.try_reserve_exact(timeline.frame_count_u64() as usize)
            .map_err(|_| format!("Cannot allocate IK keys for {id}.{}", bone.name))?;
        channels.push((bone.name.as_str(), keys));
    }

    let start = timeline.start_frame;
    for f in start..=timeline.end_frame.max(start) {
        let changed = solver.solve_at(f as f64);
        if changed {
            for (i, rot) in rotations.iter_mut().enumerate() {
                let world = solver.delta(i).decompose_trs().1.normalized();
                *rot = inv.mul(world).mul(rig_rot).normalized();
            }
        }
        for (i, (_, keys)) in channels.iter_mut().enumerate() {
            let value = if changed {
                let local = match solver.parent[i] {
                    Some(p) => quat_conjugate(rotations[p]).mul(rotations[i]).normalized(),
                    None => rotations[i],
                };
                let mut deg = quat_to_euler_xyz_deg(local);
                // Follow the nearest Euler branch across the ±180° seam.
                if let Some(prev) = keys.last() {
                    for (v, old) in deg.iter_mut().zip(prev.value) {
                        *v += ((old - *v) / 360.0).round() * 360.0;
                    }
                }
                deg
            } else {
                keys.last().unwrap().value
            };
            keys.push(Keyframe {
                frame: f as f64,
                value,
                easing: Easing::Linear,
            });
        }
    }
    // Preserve the exporter's stable (rig id, bone name) channel order.
    channels.sort_unstable_by_key(|(name, _)| *name);
    for (bone, keyframes) in channels {
        if keyframes.iter().any(|k| k.value.iter().any(|v| v.abs() > 1e-6)) {
            out.push(AnimTrack {
                target_id: id.to_owned(),
                channel: AnimChannel::BoneRotDeg { bone: bone.to_owned() },
                keyframes,
            });
        }
    }
    Ok(())
}
