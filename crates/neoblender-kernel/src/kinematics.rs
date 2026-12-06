use neoblender_ir::{
    Aabb, AnimChannel, AnimTrack, Constraint, Easing, EvaluatedFrame, Keyframe, Mat4, Quat, Rig, Scene, TriMesh, Vec3,
};
use std::collections::{BTreeMap, HashMap, HashSet};

/// Evaluate the entire scene (object hierarchy, FK/IK rigs, animations, camera) at any fractional frame.
pub fn evaluate_frame(scene: &Scene, frame: f64) -> EvaluatedFrame {
    // 1. Gather per-object animated TRS overrides
    let mut trs_override: HashMap<&str, ([f64; 3], [f64; 3], [f64; 3])> = HashMap::new();
    for (id, obj) in &scene.objects {
        trs_override.insert(
            id.as_str(),
            (
                obj.transform.translation,
                obj.transform.rotation_deg,
                obj.transform.scale,
            ),
        );
    }

    let mut cam = scene.active_camera();
    let mut bone_rot_overrides: HashMap<(String, String), [f64; 3]> = HashMap::new();
    let mut ik_targets: BTreeMap<(String, String), ([f64; 3], u32)> = BTreeMap::new();

    for track in &scene.animations {
        let Some(val) = track.sample(frame) else { continue };
        match &track.channel {
            AnimChannel::Translation => {
                if let Some(entry) = trs_override.get_mut(track.target_id.as_str()) {
                    entry.0 = val;
                }
            }
            AnimChannel::RotationDeg => {
                if let Some(entry) = trs_override.get_mut(track.target_id.as_str()) {
                    entry.1 = val;
                }
            }
            AnimChannel::Scale => {
                if let Some(entry) = trs_override.get_mut(track.target_id.as_str()) {
                    entry.2 = val;
                }
            }
            AnimChannel::CameraPos => {
                if track.target_id == cam.id || track.target_id == "main" {
                    cam.position = val;
                }
            }
            AnimChannel::CameraTarget => {
                if track.target_id == cam.id || track.target_id == "main" {
                    cam.target = val;
                }
            }
            AnimChannel::BoneRotDeg { bone } => {
                bone_rot_overrides.insert((track.target_id.clone(), bone.clone()), val);
            }
            AnimChannel::IkTarget { tip_bone, chain } => {
                ik_targets.insert((track.target_id.clone(), tip_bone.clone()), (val, *chain));
            }
        }
    }

    // 2. Evaluate all Rigs (FK + Analytical 2-Bone / FABRIK Multi-Bone IK + bone limits + pole targets)
    let mut bone_limits: HashMap<(String, String), ([f64; 3], [f64; 3])> = HashMap::new();
    let mut ik_poles: HashMap<(String, String), [f64; 3]> = HashMap::new();
    for c in &scene.constraints {
        match c {
            Constraint::BoneLimitRotation {
                rig_id,
                bone,
                min_deg,
                max_deg,
            } => {
                bone_limits.insert((rig_id.clone(), bone.clone()), (*min_deg, *max_deg));
            }
            Constraint::IkPoleTarget { rig_id, tip_bone, pole } => {
                ik_poles.insert((rig_id.clone(), tip_bone.clone()), *pole);
            }
            _ => {}
        }
    }
    let mut bone_world: BTreeMap<(String, String), (Mat4, [f64; 3], [f64; 3])> = BTreeMap::new();
    for (rig_id, rig) in &scene.rigs {
        let solved = solve_rig(rig, &bone_rot_overrides, &ik_targets, &bone_limits, &ik_poles);
        for (bname, data) in solved {
            bone_world.insert((rig_id.clone(), bname), data);
        }
    }

    // 3. Evaluate hierarchical object world matrices (resolve parents recursively with cycle guard)
    let mut object_world: BTreeMap<String, Mat4> = BTreeMap::new();
    let obj_ids: Vec<String> = scene.objects.keys().cloned().collect();
    for id in &obj_ids {
        resolve_object_world(id, scene, &trs_override, &bone_world, &mut object_world, 0);
    }

    // 3b. Evaluate object constraints (LookAt, CopyLocation, CopyRotation, LimitLocation) in declaration order
    apply_object_constraints(&scene.constraints, &mut object_world);

    // 4. Compute per-object world AABBs and global scene AABB
    let mut object_aabb = BTreeMap::new();
    let mut scene_aabb = Aabb::EMPTY;
    for (id, obj) in &scene.objects {
        if !obj.visible {
            continue;
        }
        if let (Some(mesh), Some(wmat)) = (scene.meshes.get(&obj.mesh_id), object_world.get(id)) {
            let mut aabb = mesh.aabb().transform(wmat);
            if let Some(attach) = &obj.rig_attach {
                if attach.bone_name.is_none()
                    && mesh.skin_joints.len() == mesh.positions.len()
                    && mesh.skin_weights.len() == mesh.positions.len()
                {
                    if let Some(rig) = scene.rigs.get(&attach.rig_id) {
                        let matrices: Vec<Mat4> = rig
                            .bones
                            .iter()
                            .map(|b| {
                                bone_world
                                    .get(&(rig.id.clone(), b.name.clone()))
                                    .map_or(Mat4::IDENTITY, |v| v.0)
                            })
                            .collect();
                        aabb = Aabb::EMPTY;
                        for (i, p) in mesh.positions.iter().enumerate() {
                            let p = wmat.transform_point(Vec3::from_array(*p));
                            let mut posed = Vec3::ZERO;
                            let mut sum = 0.;
                            for (&j, &w) in mesh.skin_joints[i].iter().zip(&mesh.skin_weights[i]) {
                                if let Some(m) = matrices.get(j as usize).filter(|_| w > 0.) {
                                    posed += m.transform_point(p) * w as f64;
                                    sum += w as f64;
                                }
                            }
                            aabb.expand_point(if sum > 1e-6 { posed / sum } else { p });
                        }
                    }
                }
            }
            if aabb.is_valid() {
                scene_aabb = scene_aabb.merge(&aabb);
                object_aabb.insert(id.clone(), aabb);
            }
        }
    }

    // 5. Resolve camera auto-framing if specified and not overridden by animated CameraPos
    let has_anim_cam = scene
        .animations
        .iter()
        .any(|t| matches!(t.channel, AnimChannel::CameraPos) && (t.target_id == cam.id || t.target_id == "main"));
    if !has_anim_cam {
        if let Some(af) = &cam.auto_frame {
            let mut target_box = Aabb::EMPTY;
            if af.target_ids.is_empty() {
                for (id, bb) in &object_aabb {
                    let is_floor = scene
                        .objects
                        .get(id)
                        .map(|o| {
                            o.tags.iter().any(|t| t == "floor" || t == "backdrop")
                                || id.contains("floor")
                                || id.contains("ground")
                        })
                        .unwrap_or(false);
                    if !is_floor {
                        target_box = target_box.merge(bb);
                    }
                }
                if !target_box.is_valid() {
                    target_box = scene_aabb;
                }
            } else {
                for tid in &af.target_ids {
                    if let Some(bb) = object_aabb.get(tid) {
                        target_box = target_box.merge(bb);
                    }
                }
            }
            if target_box.is_valid() {
                let center = target_box.center();
                let radius = (target_box.diagonal() * 0.5).max(0.1);
                let fov_y = cam.fov_y_rad(16.0 / 9.0);
                let fill = af.fill.clamp(0.2, 0.95);
                let dist = (radius / ((fov_y * 0.5).sin() * fill)).max(radius * 1.6);
                let az = af.azimuth_deg.to_radians();
                let el = af.elevation_deg.to_radians();
                let dir = Vec3::new(el.cos() * az.sin(), -el.cos() * az.cos(), el.sin());
                cam.target = center.to_array();
                cam.position = (center + dir * dist).to_array();
            }
        }
    }

    EvaluatedFrame {
        frame,
        object_world,
        object_aabb,
        bone_world,
        camera_pos: cam.position,
        camera_target: cam.target,
        scene_aabb,
    }
}

fn resolve_object_world(
    id: &str,
    scene: &Scene,
    trs: &HashMap<&str, ([f64; 3], [f64; 3], [f64; 3])>,
    bone_world: &BTreeMap<(String, String), (Mat4, [f64; 3], [f64; 3])>,
    out: &mut BTreeMap<String, Mat4>,
    depth: usize,
) -> Mat4 {
    if let Some(&m) = out.get(id) {
        return m;
    }
    if depth > 32 {
        return Mat4::IDENTITY;
    }
    let Some(obj) = scene.objects.get(id) else {
        return Mat4::IDENTITY;
    };
    let (t, r, s) = trs.get(id).copied().unwrap_or((
        obj.transform.translation,
        obj.transform.rotation_deg,
        obj.transform.scale,
    ));
    let local = Mat4::from_trs(Vec3::from_array(t), Quat::from_euler_xyz_deg(r), Vec3::from_array(s));

    let world = if let Some(attach) = &obj.rig_attach {
        if let Some(bname) = &attach.bone_name {
            if let Some(&(bone_delta, _, _)) = bone_world.get(&(attach.rig_id.clone(), bname.clone())) {
                bone_delta.mul(&local)
            } else {
                local
            }
        } else {
            local
        }
    } else if let Some(pid) = &obj.parent {
        let pm = resolve_object_world(pid, scene, trs, bone_world, out, depth + 1);
        pm.mul(&local)
    } else {
        local
    };

    out.insert(id.to_string(), world);
    world
}

/// Apply object-level animation constraints (`LookAt`, `CopyLocation`, `CopyRotation`, `LimitLocation`).
fn apply_object_constraints(constraints: &[Constraint], object_world: &mut BTreeMap<String, Mat4>) {
    for c in constraints {
        match c {
            Constraint::LookAt {
                object_id,
                target_id,
                aim_axis,
                up_axis,
                influence,
            } => {
                let (Some(&om), Some(&tm)) = (object_world.get(object_id), object_world.get(target_id)) else {
                    continue;
                };
                let (pos, cur_rot, scale) = om.decompose_trs();
                let target_pos = Vec3::new(tm.cols[3][0], tm.cols[3][1], tm.cols[3][2]);
                let to_target = target_pos - pos;
                if to_target.length_sq() < 1e-12 {
                    continue;
                }
                let fwd = to_target.normalized();
                let mut up = Vec3::from_array(*up_axis).normalized();
                if up.length_sq() < 0.5 || fwd.dot(up).abs() > 0.999 {
                    up = if fwd.z.abs() < 0.9 { Vec3::Z } else { Vec3::Y };
                }
                // Build a right-handed frame aligning local `aim_axis` -> `fwd` and `up_axis` -> `up`.
                let local_aim = Vec3::from_array(*aim_axis).normalized();
                let base_q = Quat::from_to(local_aim, fwd);
                // Twist around `fwd` to align rotated `up_axis` with desired world `up`
                let local_up_world = base_q.rotate_vec3(up);
                let proj_cur = local_up_world - fwd * local_up_world.dot(fwd);
                let proj_des = up - fwd * up.dot(fwd);
                let target_rot = if proj_cur.length_sq() > 1e-10 && proj_des.length_sq() > 1e-10 {
                    let twist = Quat::from_to(proj_cur.normalized(), proj_des.normalized());
                    twist.mul(base_q).normalized()
                } else {
                    base_q
                };
                let w = influence.clamp(0.0, 1.0);
                let final_rot = cur_rot.slerp(target_rot, w);
                object_world.insert(object_id.clone(), Mat4::from_trs(pos, final_rot, scale));
            }
            Constraint::CopyLocation {
                object_id,
                target_id,
                offset,
                influence,
            } => {
                let (Some(&om), Some(&tm)) = (object_world.get(object_id), object_world.get(target_id)) else {
                    continue;
                };
                let (pos, rot, scale) = om.decompose_trs();
                let tpos = Vec3::new(tm.cols[3][0], tm.cols[3][1], tm.cols[3][2]) + Vec3::from_array(*offset);
                let w = influence.clamp(0.0, 1.0);
                let final_pos = pos * (1.0 - w) + tpos * w;
                object_world.insert(object_id.clone(), Mat4::from_trs(final_pos, rot, scale));
            }
            Constraint::CopyRotation {
                object_id,
                target_id,
                influence,
            } => {
                let (Some(&om), Some(&tm)) = (object_world.get(object_id), object_world.get(target_id)) else {
                    continue;
                };
                let (pos, rot, scale) = om.decompose_trs();
                let (_, trot, _) = tm.decompose_trs();
                let w = influence.clamp(0.0, 1.0);
                let final_rot = rot.slerp(trot, w);
                object_world.insert(object_id.clone(), Mat4::from_trs(pos, final_rot, scale));
            }
            Constraint::LimitLocation { object_id, min, max } => {
                let Some(&om) = object_world.get(object_id) else {
                    continue;
                };
                let mut m = om;
                m.cols[3][0] = m.cols[3][0].clamp(min[0], max[0]);
                m.cols[3][1] = m.cols[3][1].clamp(min[1], max[1]);
                m.cols[3][2] = m.cols[3][2].clamp(min[2], max[2]);
                object_world.insert(object_id.clone(), m);
            }
            Constraint::BoneLimitRotation { .. } | Constraint::IkPoleTarget { .. } => {}
        }
    }
}

/// Solve Forward Kinematics + Analytical 2-Bone / FABRIK Multi-Bone Inverse Kinematics for a Rig.
/// Returns map of `bone_name -> (world_delta_matrix, posed_head_world, posed_tail_world)`.
fn solve_rig(
    rig: &Rig,
    bone_rots: &HashMap<(String, String), [f64; 3]>,
    ik_targets: &BTreeMap<(String, String), ([f64; 3], u32)>,
    bone_limits: &HashMap<(String, String), ([f64; 3], [f64; 3])>,
    ik_poles: &HashMap<(String, String), [f64; 3]>,
) -> BTreeMap<String, (Mat4, [f64; 3], [f64; 3])> {
    let rig_mat = rig.origin.to_mat4();
    let n = rig.bones.len();
    let mut name_to_idx: HashMap<&str, usize> = HashMap::new();
    for (i, b) in rig.bones.iter().enumerate() {
        name_to_idx.insert(b.name.as_str(), i);
    }

    let mut rest_head = vec![Vec3::ZERO; n];
    let mut rest_tail = vec![Vec3::ZERO; n];
    let mut rest_dir = vec![Vec3::Z; n];
    let mut bone_len = vec![0.0; n];

    for (i, b) in rig.bones.iter().enumerate() {
        rest_head[i] = rig_mat.transform_point(Vec3::from_array(b.head));
        rest_tail[i] = rig_mat.transform_point(Vec3::from_array(b.tail));
        let d = rest_tail[i] - rest_head[i];
        bone_len[i] = d.length().max(1e-6);
        rest_dir[i] = d / bone_len[i];
    }

    // Pass 1: Forward Kinematics (parent -> child)
    let mut posed_head = rest_head.clone();
    let mut posed_tail = rest_tail.clone();
    let mut posed_rot = vec![Quat::IDENTITY; n];

    for (i, b) in rig.bones.iter().enumerate() {
        let mut deg = bone_rots
            .get(&(rig.id.clone(), b.name.clone()))
            .copied()
            .unwrap_or([0.0; 3]);
        if let Some(&(lo, hi)) = bone_limits.get(&(rig.id.clone(), b.name.clone())) {
            deg[0] = deg[0].clamp(lo[0], hi[0]);
            deg[1] = deg[1].clamp(lo[1], hi[1]);
            deg[2] = deg[2].clamp(lo[2], hi[2]);
        }
        let local_rot = Quat::from_euler_xyz_deg(deg);

        if let Some(pname) = &b.parent {
            if let Some(&pi) = name_to_idx.get(pname.as_str()) {
                let p_rot = posed_rot[pi];
                let rel_head = rest_head[i] - rest_head[pi];
                posed_head[i] = posed_head[pi] + p_rot.rotate_vec3(rel_head);
                let w_rot = p_rot.mul(local_rot).normalized();
                posed_rot[i] = w_rot;
                let dir = w_rot.rotate_vec3(rest_dir[i]);
                posed_tail[i] = posed_head[i] + dir * bone_len[i];
                continue;
            }
        }
        posed_rot[i] = local_rot;
        posed_tail[i] = posed_head[i] + local_rot.rotate_vec3(rest_dir[i]) * bone_len[i];
    }

    // Pass 2: Inverse Kinematics (FABRIK + exact 2-bone convergence) for each active IK target!
    for ((rid, tip_name), &(target_arr, chain_len)) in ik_targets {
        if rid != &rig.id {
            continue;
        }
        let Some(&tip_idx) = name_to_idx.get(tip_name.as_str()) else {
            continue;
        };
        // Build the chain from the tip up: `chain_len` bones (Blender's chain_count), 0 = up to the root.
        // Bones above the chain keep their FK pose; the chain's top joint stays pinned to its posed head.
        let mut chain = vec![tip_idx];
        let mut curr = tip_idx;
        while chain_len == 0 || chain.len() < chain_len as usize {
            let Some(pname) = &rig.bones[curr].parent else { break };
            if let Some(&pi) = name_to_idx.get(pname.as_str()) {
                chain.push(pi);
                curr = pi;
            } else {
                break;
            }
        }
        chain.reverse(); // [root, ..., tip]
        if chain.is_empty() {
            continue;
        }

        let target = Vec3::from_array(target_arr);
        let root_pos = posed_head[chain[0]];
        let m = chain.len();
        let lengths: Vec<f64> = chain.iter().map(|&bi| bone_len[bi]).collect();
        let total_len: f64 = lengths.iter().sum();

        // Joint positions: joints[0] = root head, ..., joints[m] = tip tail
        let mut joints: Vec<Vec3> = Vec::with_capacity(m + 1);
        for &bi in &chain {
            joints.push(posed_head[bi]);
        }
        joints.push(posed_tail[*chain.last().unwrap()]);

        let dist_to_target = (target - root_pos).length();
        if dist_to_target >= total_len - 1e-6 {
            // Fully stretched toward target
            let dir = (target - root_pos).normalized();
            joints[0] = root_pos;
            for k in 0..m {
                joints[k + 1] = joints[k] + dir * lengths[k];
            }
        } else {
            // Bias intermediate joints toward the explicit pole target (if provided) or a clean bend plane
            if m >= 2 {
                let d0 = (target - joints[0]).normalized();
                if let Some(&pole_arr) = ik_poles.get(&(rig.id.clone(), tip_name.clone())) {
                    let pole_vec = Vec3::from_array(pole_arr) - joints[0];
                    let bend = pole_vec - d0 * pole_vec.dot(d0);
                    if bend.length_sq() > 1e-8 {
                        let bend_dir = bend.normalized();
                        for k in 1..m {
                            let proj = joints[k] - joints[0];
                            let along = proj.dot(d0);
                            let perp_len = (proj - d0 * along).length().max(lengths[k - 1] * 0.15);
                            joints[k] = joints[0] + d0 * along + bend_dir * perp_len;
                        }
                    }
                } else {
                    let mid_offset = (joints[1] - joints[0]).cross(d0).length();
                    if mid_offset < 1e-4 {
                        let pole = if d0.y.abs() < 0.9 {
                            Vec3::new(0.0, -1.0, 0.3).normalized()
                        } else {
                            Vec3::X
                        };
                        let bend = (pole - d0 * pole.dot(d0)).normalized();
                        joints[1] += bend * (lengths[0] * 0.1);
                    }
                }
            }

            // FABRIK iterations (16 iterations -> sub-0.1mm accuracy)
            for _ in 0..16 {
                // Backward reaching (from tip to root)
                joints[m] = target;
                for k in (0..m).rev() {
                    let dir = (joints[k] - joints[k + 1]).normalized();
                    joints[k] = joints[k + 1] + dir * lengths[k];
                }
                // Forward reaching (pin root back to root_pos)
                joints[0] = root_pos;
                for k in 0..m {
                    let dir = (joints[k + 1] - joints[k]).normalized();
                    joints[k + 1] = joints[k] + dir * lengths[k];
                }
                if (joints[m] - target).length() < 1e-5 {
                    break;
                }
            }
        }

        // Write solved positions and minimal rotations back to chain bones
        for (k, &bi) in chain.iter().enumerate() {
            posed_head[bi] = joints[k];
            posed_tail[bi] = joints[k + 1];
            let new_dir = (joints[k + 1] - joints[k]).normalized();
            posed_rot[bi] = Quat::from_to(rest_dir[bi], new_dir);
        }
    }

    // Build delta world matrix for every bone: transforms a rest-space point attached to bone i into posed world space!
    // P_posed = posed_head[i] + posed_rot[i] * (P_rest - rest_head[i])
    let mut out = BTreeMap::new();
    for (i, b) in rig.bones.iter().enumerate() {
        let delta = Mat4::from_translation(posed_head[i])
            .mul(&posed_rot[i].to_mat4())
            .mul(&Mat4::from_translation(-rest_head[i]));
        out.insert(
            b.name.clone(),
            (delta, posed_head[i].to_array(), posed_tail[i].to_array()),
        );
    }
    out
}

/// Automatically compute normalized inverse-distance skinning weights (up to 4 bones/vertex) for a mesh bound to a Rig.
pub fn compute_auto_skin_weights(mesh: &mut TriMesh, rig: &Rig) {
    if rig.bones.is_empty() || mesh.positions.is_empty() {
        return;
    }
    let rig_mat = rig.origin.to_mat4();
    let segs: Vec<(Vec3, Vec3)> = rig
        .bones
        .iter()
        .map(|b| {
            (
                rig_mat.transform_point(Vec3::from_array(b.head)),
                rig_mat.transform_point(Vec3::from_array(b.tail)),
            )
        })
        .collect();

    mesh.skin_joints.clear();
    mesh.skin_weights.clear();
    mesh.skin_joints.reserve(mesh.positions.len());
    mesh.skin_weights.reserve(mesh.positions.len());

    for &p_arr in &mesh.positions {
        let p = Vec3::from_array(p_arr);
        let mut weights: Vec<(u16, f64)> = segs
            .iter()
            .enumerate()
            .map(|(bi, &(a, b))| {
                let ab = b - a;
                let t = ((p - a).dot(ab) / ab.length_sq().max(1e-9)).clamp(0.0, 1.0);
                let closest = a + ab * t;
                let d = (p - closest).length();
                // Smooth heat-like inverse fourth-power falloff
                let w = 1.0 / (d * d * d * d + 1e-5);
                (bi as u16, w)
            })
            .collect();
        weights.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        weights.truncate(4);
        let sum: f64 = weights.iter().map(|(_, w)| *w).sum::<f64>().max(1e-12);
        let mut j_arr = [0u16; 4];
        let mut w_arr = [0.0f32; 4];
        for (slot, (bi, w)) in weights.into_iter().enumerate() {
            j_arr[slot] = bi;
            w_arr[slot] = (w / sum) as f32;
        }
        mesh.skin_joints.push(j_arr);
        mesh.skin_weights.push(w_arr);
    }
}

fn quat_conjugate(q: Quat) -> Quat {
    Quat {
        x: -q.x,
        y: -q.y,
        z: -q.z,
        w: q.w,
    }
}

fn quat_to_euler_xyz_deg(q: Quat) -> [f64; 3] {
    let m = q.normalized().to_mat4();
    let ry = (-m.cols[0][2]).clamp(-1.0, 1.0).asin();
    let (rx, rz) = if ry.cos().abs() < 1e-8 {
        ((-m.cols[2][1]).atan2(m.cols[1][1]), 0.0)
    } else {
        (m.cols[1][2].atan2(m.cols[2][2]), m.cols[0][1].atan2(m.cols[0][0]))
    };
    [rx.to_degrees(), ry.to_degrees(), rz.to_degrees()]
}

/// Bake `AnimChannel::IkTarget` rig tracks into per-frame `AnimChannel::BoneRotDeg` tracks
/// so exporters that serialize skeletal joint rotations (such as glTF/GLB) preserve exact IK motion.
pub fn bake_ik_to_bone_tracks(scene: &Scene) -> Scene {
    let ik_rigs: HashSet<String> = scene
        .animations
        .iter()
        .filter_map(|t| match &t.channel {
            AnimChannel::IkTarget { .. } if scene.rigs.contains_key(&t.target_id) => Some(t.target_id.clone()),
            _ => None,
        })
        .collect();
    if ik_rigs.is_empty() {
        return scene.clone();
    }

    let start = scene.timeline.start_frame;
    let end = scene.timeline.end_frame.max(start);
    let frame_count = (end - start + 1) as usize;

    let mut per_bone: BTreeMap<(String, String), Vec<Keyframe>> = BTreeMap::new();
    let mut prev_euler: HashMap<(String, String), [f64; 3]> = HashMap::new();

    for f in start..=end {
        let ev = evaluate_frame(scene, f as f64);
        for (rig_id, rig) in &scene.rigs {
            if !ik_rigs.contains(rig_id) {
                continue;
            }
            let rig_rot = Quat::from_euler_xyz_deg(rig.origin.rotation_deg).normalized();
            let rig_rot_inv = quat_conjugate(rig_rot);

            let mut rig_space_rot: HashMap<&str, Quat> = HashMap::with_capacity(rig.bones.len());
            for bone in &rig.bones {
                let world_rot = ev
                    .bone_world
                    .get(&(rig_id.clone(), bone.name.clone()))
                    .map(|(delta, _, _)| delta.decompose_trs().1.normalized())
                    .unwrap_or(Quat::IDENTITY);
                let r_rig = rig_rot_inv.mul(world_rot).mul(rig_rot).normalized();
                rig_space_rot.insert(bone.name.as_str(), r_rig);
            }

            for bone in &rig.bones {
                let r_rig = rig_space_rot.get(bone.name.as_str()).copied().unwrap_or(Quat::IDENTITY);
                let r_local = if let Some(pname) = &bone.parent {
                    let p_rig = rig_space_rot.get(pname.as_str()).copied().unwrap_or(Quat::IDENTITY);
                    quat_conjugate(p_rig).mul(r_rig).normalized()
                } else {
                    r_rig
                };
                let mut deg = quat_to_euler_xyz_deg(r_local);
                let key = (rig_id.clone(), bone.name.clone());
                if let Some(prev) = prev_euler.get(&key) {
                    for i in 0..3 {
                        let shift = ((prev[i] - deg[i]) / 360.0).round() * 360.0;
                        deg[i] += shift;
                    }
                }
                prev_euler.insert(key.clone(), deg);
                per_bone
                    .entry(key)
                    .or_insert_with(|| Vec::with_capacity(frame_count))
                    .push(Keyframe {
                        frame: f as f64,
                        value: deg,
                        easing: Easing::Linear,
                    });
            }
        }
    }

    let mut baked = scene.clone();
    baked.animations.retain(|t| {
        if !ik_rigs.contains(&t.target_id) {
            return true;
        }
        !matches!(t.channel, AnimChannel::IkTarget { .. } | AnimChannel::BoneRotDeg { .. })
    });
    for ((rig_id, bone), keyframes) in per_bone {
        let non_identity = keyframes.iter().any(|k| k.value.iter().any(|v| v.abs() > 1e-6));
        if non_identity {
            baked.animations.push(AnimTrack {
                target_id: rig_id,
                channel: AnimChannel::BoneRotDeg { bone },
                keyframes,
            });
        }
    }
    baked
}
