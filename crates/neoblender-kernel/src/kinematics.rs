use crate::ik::{self, bone_rest_frame, Mat3};
use neoblender_ir::{
    Aabb, AnimChannel, AnimTrack, Camera, Constraint, Easing, EvaluatedFrame, Keyframe, Mat4, MeshPose, Quat, Rig,
    Scene, SceneObject, SceneObservation, Transform, TriMesh, Vec3,
};
use std::collections::{BTreeMap, HashMap, HashSet};

/// Evaluate the entire scene (object hierarchy, FK/IK rigs, animations, camera) at any fractional frame.
pub fn evaluate_frame(scene: &Scene, frame: f64) -> EvaluatedFrame {
    evaluate_frame_measured(scene, frame, None)
}

/// Evaluate a frame with optional local bounds from the same mesh versions.
/// Only rigid bounds may be reused. Skinning and all world transforms are dynamic.
pub fn evaluate_frame_measured(scene: &Scene, frame: f64, measured: Option<&SceneObservation>) -> EvaluatedFrame {
    // Base transforms already live on the objects. Store only animated
    // overrides, avoiding a second map of every static part.
    let mut trs_override = HashMap::new();
    let mut bone_rot_overrides = HashMap::new();
    let mut ik_targets = BTreeMap::new();

    for track in &scene.animations {
        if matches!(track.channel, AnimChannel::CameraPos | AnimChannel::CameraTarget) {
            continue;
        }
        let Some(val) = track.sample(frame) else { continue };
        match &track.channel {
            AnimChannel::Translation | AnimChannel::RotationDeg | AnimChannel::Scale => {
                let id = track.target_id.as_str();
                let Some(obj) = scene.objects.get(id) else { continue };
                let t = trs_override.entry(id).or_insert(obj.transform);
                apply_trs(t, &track.channel, val);
            }
            AnimChannel::CameraPos | AnimChannel::CameraTarget => {}
            AnimChannel::BoneRotDeg { bone } => {
                bone_rot_overrides.insert((track.target_id.clone(), bone.clone()), val);
            }
            AnimChannel::IkTarget { tip_bone, chain } => {
                ik_targets.insert((track.target_id.clone(), tip_bone.clone()), (val, *chain));
            }
        }
    }

    // 2. Evaluate all Rigs (FK + bone limits, then Blender-legacy IK trees with pole targets)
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

    // Resolve hidden and visible ancestors once, regardless of lexical order.
    let mut object_world = scene.map_hierarchy::<Mat4>(|id, obj, parent| {
        let local = trs_override.get(id).unwrap_or(&obj.transform).to_mat4();
        if let Some(attachment) = &obj.rig_attach {
            if let Some(bone) = &attachment.bone_name {
                if let Some((delta, _, _)) = bone_world.get(&(attachment.rig_id.clone(), bone.clone())) {
                    return delta.mul(&local);
                }
            }
            return local;
        }
        parent.map_or(local, |p| p.mul(&local))
    });

    // 3b. Evaluate object constraints (LookAt, CopyLocation, CopyRotation, LimitLocation) in declaration order
    apply_object_constraints(&scene.constraints, &mut object_world);

    // 4. Instanced objects share local bounds, never world or posed
    // bounds. A frame-local cache cannot go stale after an in-place edit.
    let mut local_bounds: HashMap<&str, Aabb> = HashMap::new();
    let mut object_aabb = BTreeMap::new();
    let mut scene_aabb = Aabb::EMPTY;
    for (id, obj) in &scene.objects {
        if !obj.visible {
            continue;
        }
        if let (Some(mesh), Some(wmat)) = (scene.meshes.get(&obj.mesh_id), object_world.get(id)) {
            let pose = MeshPose::with_bones(scene, obj, mesh, *wmat, &bone_world);
            let aabb = if pose.skinned() {
                let mut aabb = Aabb::EMPTY;
                for p in pose.vertices() {
                    aabb.expand_point(p);
                }
                aabb
            } else if let Some(local) = measured.and_then(|m| m.local_bounds(&obj.mesh_id)) {
                local.transform(wmat)
            } else if scene.objects.len() == 1 || mesh.positions.len() < 32 {
                mesh.aabb().transform(wmat)
            } else {
                local_bounds
                    .entry(&obj.mesh_id)
                    .or_insert_with(|| mesh.aabb())
                    .transform(wmat)
            };
            if aabb.is_valid() {
                scene_aabb = scene_aabb.merge(&aabb);
                object_aabb.insert(id.clone(), aabb);
            }
        }
    }

    let cam = active_pose(scene, frame, &object_aabb, scene_aabb);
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

fn active_pose(scene: &Scene, frame: f64, bounds: &BTreeMap<String, Aabb>, scene_bounds: Aabb) -> Camera {
    let mut camera = scene.active_camera();
    let mut positioned = false;
    for track in &scene.animations {
        if track.target_id != camera.id && track.target_id != "main" {
            continue;
        }
        match track.channel {
            AnimChannel::CameraPos => {
                positioned = true;
                if let Some(v) = track.sample(frame) {
                    camera.position = v;
                }
            }
            AnimChannel::CameraTarget => {
                if let Some(v) = track.sample(frame) {
                    camera.target = v;
                }
            }
            _ => {}
        }
    }
    if !positioned {
        auto_frame_camera(scene, &mut camera, bounds, scene_bounds);
    }

    camera
}

fn apply_trs(t: &mut Transform, channel: &AnimChannel, value: [f64; 3]) {
    match channel {
        AnimChannel::Translation => t.translation = value,
        AnimChannel::RotationDeg => t.rotation_deg = value,
        AnimChannel::Scale => t.scale = value,
        _ => unreachable!("object transform channel"),
    }
}

/// A sequence of read-only samples. The scene cannot be edited while the
/// evaluator is alive. At most one frame is retained, independent of the
/// number of keys. A hierarchy, skin or constraint affected by a moving
/// object always goes through the full solver.
pub struct FrameSampler<'s> {
    scene: &'s Scene,
    current: Option<EvaluatedFrame>,
    measured: Option<&'s SceneObservation>,
    plan: std::cell::OnceCell<Option<IndependentTracks<'s>>>,
}

struct IndependentTracks<'s> {
    fixed: Aabb,
    moving: Vec<MovingPart<'s>>,
}

struct MovingPart<'s> {
    id: &'s str,
    obj: &'s SceneObject,
    bounds: Option<Aabb>,
    tracks: Vec<&'s AnimTrack>,
}

impl<'s> IndependentTracks<'s> {
    fn prepare(scene: &'s Scene, first: &EvaluatedFrame, measured: Option<&SceneObservation>) -> Option<Self> {
        if scene.animations.is_empty() {
            return Some(Self {
                fixed: first.scene_aabb,
                moving: Vec::new(),
            });
        }
        // Track order matters when a single channel occurs more than once.
        let mut affected: BTreeMap<&str, Vec<&AnimTrack>> = BTreeMap::new();
        for track in &scene.animations {
            match track.channel {
                AnimChannel::Translation | AnimChannel::RotationDeg | AnimChannel::Scale => {
                    affected.entry(&track.target_id).or_default().push(track);
                }
                AnimChannel::CameraPos | AnimChannel::CameraTarget => {}
                _ => return None,
            }
        }
        if !affected.is_empty()
            && (!scene.constraints.is_empty()
                || scene
                    .objects
                    .values()
                    .any(|o| o.parent.as_ref().is_some_and(|id| affected.contains_key(id.as_str()))))
        {
            return None;
        }
        let fixed = first
            .object_aabb
            .iter()
            .filter(|(id, _)| !affected.contains_key(id.as_str()))
            .fold(Aabb::EMPTY, |a, (_, b)| a.merge(b));
        let mut moving = Vec::with_capacity(affected.len());
        for (id, tracks) in affected {
            let obj = scene.objects.get(id)?;
            if obj.parent.is_some() || obj.rig_attach.is_some() {
                return None;
            }
            let bounds = scene.meshes.get(&obj.mesh_id).filter(|_| obj.visible).map(|mesh| {
                measured
                    .and_then(|m| m.local_bounds(&obj.mesh_id))
                    .unwrap_or_else(|| mesh.aabb())
            });
            moving.push(MovingPart {
                id,
                obj,
                bounds,
                tracks,
            });
        }
        Some(Self { fixed, moving })
    }
    fn update(&self, scene: &Scene, ev: &mut EvaluatedFrame, f: f64) {
        ev.frame = f;
        if scene.animations.is_empty() {
            return;
        }
        ev.scene_aabb = self.fixed;
        for &MovingPart {
            id,
            obj,
            bounds,
            ref tracks,
        } in &self.moving
        {
            let mut t = obj.transform;
            for track in tracks {
                if let Some(v) = track.sample(f) {
                    apply_trs(&mut t, &track.channel, v)
                }
            }
            let m = t.to_mat4();
            *ev.object_world.get_mut(id).unwrap() = m;
            if let Some(bb) = bounds {
                let b = bb.transform(&m);
                if b.is_valid() {
                    ev.scene_aabb = ev.scene_aabb.merge(&b);
                    if let Some(prev) = ev.object_aabb.get_mut(id) {
                        *prev = b;
                    } else {
                        ev.object_aabb.insert(id.to_string(), b);
                    }
                } else {
                    ev.object_aabb.remove(id);
                }
            }
        }
        let camera = active_pose(scene, f, &ev.object_aabb, ev.scene_aabb);
        ev.camera_pos = camera.position;
        ev.camera_target = camera.target;
    }
}

impl<'s> FrameSampler<'s> {
    pub fn new(scene: &'s Scene) -> Self {
        Self::with_measurements(scene, None)
    }

    pub(crate) fn with_measurements(scene: &'s Scene, measured: Option<&'s SceneObservation>) -> Self {
        Self {
            scene,
            measured,
            current: None,
            plan: std::cell::OnceCell::new(),
        }
    }
    pub fn sample(&mut self, frame: f64) -> &EvaluatedFrame {
        let current = self
            .current
            .get_or_insert_with(|| evaluate_frame_measured(self.scene, frame, self.measured));
        if current.frame != frame {
            match self
                .plan
                .get_or_init(|| IndependentTracks::prepare(self.scene, current, self.measured))
            {
                Some(plan) => plan.update(self.scene, current, frame),
                None => *current = evaluate_frame_measured(self.scene, frame, self.measured),
            }
        }
        current
    }
}

/// The box `cam(frame=...)` frames, from per-object world boxes of an evaluated frame: the listed objects, or with
/// none listed every visible object except floors and backdrops (tag `floor` / `backdrop`, or `floor` / `ground` in
/// the id), else the whole scene. Invalid when nothing listed is visible.
pub fn framing_box(scene: &Scene, object_aabb: &BTreeMap<String, Aabb>, scene_aabb: Aabb, ids: &[String]) -> Aabb {
    let mut target_box = Aabb::EMPTY;
    if ids.is_empty() {
        for (id, bb) in object_aabb {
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
        for tid in ids {
            if let Some(bb) = object_aabb.get(tid) {
                target_box = target_box.merge(bb);
            }
        }
    }
    target_box
}

/// `cam(..., frame=...)`: aim the camera at its [`framing_box`] from its azimuth / elevation, at the distance that
/// gives the requested fill. No change without auto-framing or when nothing framed is visible.
fn auto_frame_camera(scene: &Scene, cam: &mut Camera, object_aabb: &BTreeMap<String, Aabb>, scene_aabb: Aabb) {
    let Some(af) = &cam.auto_frame else { return };
    let target_box = framing_box(scene, object_aabb, scene_aabb, &af.target_ids);
    if !target_box.is_valid() {
        return;
    }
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

/// Camera `id` (or the active camera for `None`) with its animated or auto-framed position and target at the
/// evaluated frame. [`evaluate_frame`] resolves only the active camera; this does the same for any camera.
pub fn camera_at(scene: &Scene, ev: &EvaluatedFrame, id: Option<&str>) -> Option<Camera> {
    let active = scene.active_camera();
    if id.is_none_or(|id| id == active.id) {
        let mut cam = active;
        cam.position = ev.camera_pos;
        cam.target = ev.camera_target;
        return Some(cam);
    }
    let mut cam = scene.cameras.iter().find(|c| Some(c.id.as_str()) == id)?.clone();
    let mut animated = false;
    for track in scene.animations.iter().filter(|t| t.target_id == cam.id) {
        match track.channel {
            AnimChannel::CameraPos => {
                animated = true;
                if let Some(v) = track.sample(ev.frame) {
                    cam.position = v;
                }
            }
            AnimChannel::CameraTarget => {
                if let Some(v) = track.sample(ev.frame) {
                    cam.target = v;
                }
            }
            _ => {}
        }
    }
    if !animated {
        auto_frame_camera(scene, &mut cam, &ev.object_aabb, ev.scene_aabb);
    }
    Some(cam)
}

// DSL callers get a line error on invalid intervals. A raw IR scene can
// bypass those checks. Leave an invalid axis unconstrained in that case.
fn apply_limits(v: &mut [f64], lo: &[f64; 3], hi: &[f64; 3]) {
    for i in 0..3 {
        if lo[i].is_finite() && hi[i].is_finite() && lo[i] <= hi[i] {
            v[i] = v[i].clamp(lo[i], hi[i]);
        }
    }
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
                apply_limits(&mut m.cols[3][..3], min, max);
                object_world.insert(object_id.clone(), m);
            }
            Constraint::BoneLimitRotation { .. } | Constraint::IkPoleTarget { .. } => {}
        }
    }
}

/// Solve Forward Kinematics, then Inverse Kinematics the way Blender's default IK solver does (`crate::ik`).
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
            apply_limits(&mut deg, &lo, &hi);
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

    // Pass 2: Inverse Kinematics — Blender's legacy ("Standard") IK solver, see `crate::ik`.
    let (parent_idx, rig_rot, rest_frame) = rig_rest_frames(rig, &name_to_idx);
    let mut targets: Vec<IkChainTarget> = Vec::new();
    for ((rid, tip_name), &(target, chain)) in ik_targets {
        if rid != &rig.id {
            continue;
        }
        if let Some(&tip) = name_to_idx.get(tip_name.as_str()) {
            let pole = ik_poles.get(&(rig.id.clone(), tip_name.clone())).map(|&p| {
                let angle = auto_pole_angle(&parent_idx, &rest_frame, &rest_head, &rest_tail, tip, chain);
                (Vec3::from_array(p), angle)
            });
            targets.push(IkChainTarget {
                tip,
                chain,
                position: Vec3::from_array(target),
                pole,
            });
        }
    }
    targets.sort_by_key(|t| t.tip);
    let mut pose = RigPose {
        head: &mut posed_head,
        tail: &mut posed_tail,
        rot: &mut posed_rot,
    };
    for tree in build_ik_trees(&parent_idx, &targets) {
        solve_ik_tree(&tree, &targets, &parent_idx, &rest_frame, &bone_len, rig_rot, &mut pose);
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

/// One IK constraint of a rig: tip bone (its tail is the end effector), Blender `chain_count`, target
/// and optional pole target with its Blender pole angle (radians).
struct IkChainTarget {
    tip: usize,
    chain: u32,
    position: Vec3,
    pole: Option<(Vec3, f64)>,
}

/// Bone parents (indices), the rig's rotation and every bone's world rest frame in Blender's convention.
fn rig_rest_frames(rig: &Rig, name_to_idx: &HashMap<&str, usize>) -> (Vec<Option<usize>>, Mat3, Vec<Mat3>) {
    let parent_idx = rig
        .bones
        .iter()
        .map(|b| b.parent.as_deref().and_then(|p| name_to_idx.get(p).copied()))
        .collect();
    let rig_rot = Mat3::from_quat(Quat::from_euler_xyz_deg(rig.origin.rotation_deg).normalized());
    let rest_frame = rig
        .bones
        .iter()
        .map(|b| {
            let dir = Vec3::from_array(b.tail) - Vec3::from_array(b.head);
            let dir = if dir.length() < 1e-9 { Vec3::Z } else { dir };
            rig_rot.mul(&bone_rest_frame(dir, b.roll_deg.to_radians()))
        })
        .collect();
    (parent_idx, rig_rot, rest_frame)
}

/// Pole angle that makes Blender's pole constraint turn the chain's rest bend towards the pole.
///
/// Blender aligns the root bone's X axis (rotated by the pole angle towards its Z axis) with the pole;
/// NeoBlender's `pole=` means "bend towards the pole", so the angle is chosen once from the rest pose
/// (the side the chain's inner joints bulge to, seen from the root->tip line). A straight rest chain
/// has no bend side and gets 0. The same angle is exported with the constraint to Blender.
fn auto_pole_angle(
    parent: &[Option<usize>],
    rest_frame: &[Mat3],
    rest_head: &[Vec3],
    rest_tail: &[Vec3],
    tip: usize,
    chain: u32,
) -> f64 {
    let mut bones = vec![tip];
    // Raw IRs can bypass the DSL's acyclic hierarchy check. Never walk
    // more ancestors than there are bones or more than the solver uses.
    while bones.len() < parent.len().min(256) && (chain == 0 || bones.len() < chain as usize) {
        match parent[*bones.last().unwrap()] {
            Some(p) => bones.push(p),
            None => break,
        }
    }
    let root = *bones.last().unwrap();
    let origin = rest_head[root];
    let dir = (rest_tail[tip] - origin).normalized();
    let mut bend = Vec3::ZERO;
    for &b in &bones[..bones.len() - 1] {
        let off = rest_head[b] - origin;
        bend += off - dir * off.dot(dir);
    }
    let normal = dir.cross(bend);
    let (x, z) = (rest_frame[root].col(0), rest_frame[root].col(2));
    let (nx, nz) = (x.dot(normal), z.dot(normal));
    if bend.length() < 1e-9 || nx.hypot(nz) < 1e-9 * normal.length().max(1e-300) {
        return 0.0;
    }
    let angle = (-nx).atan2(nz);
    let up = x * angle.cos() + z * angle.sin();
    if up.dot(bend) < 0.0 {
        if angle > 0.0 {
            angle - std::f64::consts::PI
        } else {
            angle + std::f64::consts::PI
        }
    } else {
        angle
    }
}

/// Blender pole angles (radians) NeoBlender uses for each `(rig, tip_bone)` IK pole target, so exporters
/// can write the same `pole_angle` on Blender's IK constraint.
pub fn ik_pole_angles(scene: &Scene) -> BTreeMap<(String, String), f64> {
    let mut out = BTreeMap::new();
    for c in &scene.constraints {
        let Constraint::IkPoleTarget { rig_id, tip_bone, .. } = c else {
            continue;
        };
        let Some(rig) = scene.rigs.get(rig_id) else { continue };
        let Some(chain) = scene.animations.iter().find_map(|t| match &t.channel {
            AnimChannel::IkTarget { tip_bone: tb, chain } if &t.target_id == rig_id && tb == tip_bone => Some(*chain),
            _ => None,
        }) else {
            continue;
        };
        let name_to_idx: HashMap<&str, usize> = rig
            .bones
            .iter()
            .enumerate()
            .map(|(i, b)| (b.name.as_str(), i))
            .collect();
        let Some(&tip) = name_to_idx.get(tip_bone.as_str()) else {
            continue;
        };
        let rig_mat = rig.origin.to_mat4();
        let head: Vec<Vec3> = rig
            .bones
            .iter()
            .map(|b| rig_mat.transform_point(Vec3::from_array(b.head)))
            .collect();
        let tail: Vec<Vec3> = rig
            .bones
            .iter()
            .map(|b| rig_mat.transform_point(Vec3::from_array(b.tail)))
            .collect();
        let (parent, _, frames) = rig_rest_frames(rig, &name_to_idx);
        let angle = auto_pole_angle(&parent, &frames, &head, &tail, tip, chain);
        out.insert((rig_id.clone(), tip_bone.clone()), angle);
    }
    out
}

/// A Blender "pose tree": bones (root first, parents before children) solved together.
struct IkTree {
    bones: Vec<usize>,
    parent: Vec<Option<usize>>,
    /// (index into `bones` of the end-effector bone, index of the target).
    targets: Vec<(usize, usize)>,
}

/// Group IK constraints into pose trees the way Blender does: a chain whose root already carries a tree
/// with a target outside the new chain is merged into that tree (shared bones solved once, all targets
/// at the same time); otherwise it gets its own tree, solved after the earlier ones of the same root.
/// Trees are returned in evaluation order (by root bone, then list order).
fn build_ik_trees(parent: &[Option<usize>], targets: &[IkChainTarget]) -> Vec<IkTree> {
    let mut in_chain = vec![false; parent.len()];
    let mut by_root: BTreeMap<usize, Vec<IkTree>> = BTreeMap::new();
    for (ti, t) in targets.iter().enumerate() {
        // Chain from the tip up: `chain` bones, 0 = up to the armature root (Blender's chain_count).
        let mut chain = Vec::new();
        let mut cur = Some(t.tip);
        while let Some(b) = cur {
            in_chain[b] = true;
            chain.push(b);
            if chain.len() == t.chain as usize || chain.len() >= parent.len().min(256) {
                break;
            }
            cur = parent[b];
        }
        let seg = chain.len();
        let trees = by_root.entry(chain[seg - 1]).or_default();
        let mut merge = None;
        'search: for (k, tree) in trees.iter().enumerate() {
            for &(tip, _) in &tree.targets {
                let b = tree.bones[tip];
                if in_chain[b] {
                    in_chain[b] = false;
                } else {
                    merge = Some(k);
                    break 'search;
                }
            }
        }
        in_chain[t.tip] = false;
        let Some(k) = merge else {
            trees.push(IkTree {
                bones: chain.iter().rev().copied().collect(),
                parent: (0..seg).map(|a| a.checked_sub(1)).collect(),
                targets: vec![(seg - 1, ti)],
            });
            continue;
        };
        let mut tree = trees.remove(k);
        let total = tree.bones.len();
        let size = seg.min(total);
        // Skip the bones the new chain shares with the tree (both walked from the root).
        let (mut a, mut i) = (0, 0);
        while a < size && i < total {
            while i < total && tree.bones[i] != chain[seg - a - 1] {
                i += 1;
            }
            if i >= total {
                break;
            }
            while a < size && i < total && tree.bones[i] == chain[seg - a - 1] {
                a += 1;
                i += 1;
            }
        }
        let extra = seg - a;
        // Like Blender, the target refers to the last appended bone (or the tree's last one).
        tree.targets.push(((total + extra).saturating_sub(1), ti));
        if extra > 0 {
            let attach = parent[chain[extra - 1]];
            let p = (a.saturating_sub(1)..total)
                .find(|&p| Some(tree.bones[p]) == attach)
                .unwrap_or(a.saturating_sub(1));
            for j in 0..extra {
                tree.bones.push(chain[extra - j - 1]);
                tree.parent.push(Some(if j == 0 { p } else { total + j - 1 }));
            }
        }
        trees.push(tree);
    }
    by_root.into_values().flatten().collect()
}

/// Mutable posed state of a rig (world space): bone heads, tails and rest-to-pose rotations.
struct RigPose<'a> {
    head: &'a mut [Vec3],
    tail: &'a mut [Vec3],
    rot: &'a mut [Quat],
}

/// Solve one pose tree with Blender's legacy IK and write the result back into `pose`, moving every
/// descendant bone outside the tree rigidly with its parent.
fn solve_ik_tree(
    tree: &IkTree,
    targets: &[IkChainTarget],
    parent: &[Option<usize>],
    rest_frame: &[Mat3],
    bone_len: &[f64],
    rig_rot: Mat3,
    pose: &mut RigPose,
) {
    let n = parent.len();
    let frame = |rot: &[Quat], b: usize| Mat3::from_quat(rot[b]).mul(&rest_frame[b]);
    let old_frame: Vec<Mat3> = (0..n).map(|b| frame(pose.rot, b)).collect();
    let old_head: Vec<Vec3> = pose.head.to_vec();

    // Solver space (Blender): origin at the tree root's head, axes of the root's parent pose (else the
    // armature's). Joint bases are the pose rotations relative to each bone's rest orientation.
    let root = tree.bones[0];
    let space = parent[root].map_or(rig_rot, |p| old_frame[p].orthonormalized());
    let origin = old_head[root];
    let to_space = |p: Vec3| space.transpose().mul_vec(p - origin);
    let mut segs: Vec<ik::Segment> = Vec::with_capacity(tree.bones.len());
    for (a, &b) in tree.bones.iter().enumerate() {
        let (parent_pose, parent_rest, start) = match parent[b] {
            Some(p) if a > 0 => (
                old_frame[p],
                rest_frame[p],
                old_frame[p].transpose().mul_vec(old_head[b] - pose.tail[p]),
            ),
            Some(p) => (space, rest_frame[p], Vec3::ZERO),
            None => (space, rig_rot, Vec3::ZERO),
        };
        let rest = parent_rest.transpose().mul(&rest_frame[b]);
        let basis = rest.transpose().mul(&parent_pose.transpose()).mul(&old_frame[b]);
        segs.push(ik::Segment::new(tree.parent[a], start, rest, basis, bone_len[b]));
    }
    let goals: Vec<ik::Goal> = tree
        .targets
        .iter()
        .map(|&(tip, t)| ik::Goal {
            tip,
            position: to_space(targets[t].position),
            weight: 1.0,
        })
        .collect();
    let pole = tree.targets.iter().rev().find_map(|&(tip, t)| {
        targets[t].pole.map(|(pole, angle)| ik::Pole {
            tip,
            goal: to_space(targets[t].position),
            pole: to_space(pole),
            angle,
        })
    });
    ik::solve(&mut segs, &goals, pole, 500);

    // Apply the per-joint basis changes on top of the FK pose (Blender's where_is_ik_bone), then carry
    // every other descendant along rigidly, parents first.
    let mut new_frame = old_frame.clone();
    let mut moved = vec![false; n];
    let mut change = vec![None; n];
    for (a, &b) in tree.bones.iter().enumerate() {
        change[b] = Some(segs[a].basis_change());
    }
    for b in 0..n {
        let follow = parent[b].filter(|&p| moved[p]);
        if change[b].is_none() && follow.is_none() {
            continue;
        }
        let mut f = old_frame[b];
        if let Some(p) = follow {
            let carry = new_frame[p].mul(&old_frame[p].transpose());
            f = carry.mul(&f);
            pose.head[b] = pose.head[p] + carry.mul_vec(old_head[b] - old_head[p]);
        }
        if let Some(c) = change[b] {
            f = f.mul(&c);
        }
        new_frame[b] = f;
        moved[b] = true;
        pose.tail[b] = pose.head[b] + f.col(1) * bone_len[b];
        pose.rot[b] = f.mul(&rest_frame[b].transpose()).to_quat();
    }
}

/// Compute normalized inverse-distance weights for a mesh in its bind pose.
/// The caller supplies world-space positions, as stored by the DSL's skin pipe.
pub fn compute_auto_skin_weights(mesh: &mut TriMesh, rig: &Rig) {
    if rig.bones.is_empty() || mesh.positions.is_empty() {
        return;
    }
    let rig_mat = rig.origin.to_mat4();
    let segments: Vec<_> = rig
        .bones
        .iter()
        .take(u16::MAX as usize + 1)
        .map(|b| {
            let a = rig_mat.transform_point(Vec3::from_array(b.head));
            let ab = rig_mat.transform_point(Vec3::from_array(b.tail)) - a;
            (a, ab, ab.length_sq().max(1e-9))
        })
        .collect();

    // Only four influences survive. Insert into a register-sized list, keeping
    // earlier joints on a tie, including ties at the fourth slot. Preserve the
    // exact original falloff and summation so existing animations do not drift.
    let bind = |&p_arr: &[f64; 3]| {
        let p = Vec3::from_array(p_arr);
        let mut joints = [0u16; 4];
        let mut weights = [-1.0; 4];
        for (bi, &(a, ab, len_sq)) in segments.iter().enumerate() {
            let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
            let d = (p - (a + ab * t)).length();
            let w = 1.0 / (d * d * d * d + 1e-5);
            // Reject distant bones early in a large rig. On small rigs
            // these comparisons are often close to a coin toss.
            if segments.len() > 24 && w <= weights[3] {
                continue;
            }
            // Shift from the first entry smaller than the *original* weight.
            // Keeping that comparison independent lets a scattered rig use
            // conditional moves instead of four unpredictable branches.
            use std::hint::select_unpredictable as pick;
            let mut carry = (bi as u16, w);
            for i in 0..3 {
                let shift = w > weights[i];
                let old = (joints[i], weights[i]);
                (joints[i], weights[i]) = pick(shift, carry, old);
                carry = pick(shift, old, carry);
            }
            (joints[3], weights[3]) = pick(w > weights[3], carry, (joints[3], weights[3]));
        }
        let n = segments.len().min(4);
        let sum = weights[..n].iter().sum::<f64>().max(1e-12);
        let mut normalized = [0.0f32; 4];
        for slot in 0..n {
            normalized[slot] = (weights[slot] / sum) as f32;
        }
        (joints, normalized)
    };
    #[cfg(not(target_arch = "wasm32"))]
    if mesh.positions.len() >= 2048
        && segments.len().saturating_mul(mesh.positions.len()) >= 32768
        && rayon::current_num_threads() > 1
    {
        use rayon::prelude::*;
        mesh.positions
            .par_iter()
            .with_min_len(256)
            .map(bind)
            .unzip_into_vecs(&mut mesh.skin_joints, &mut mesh.skin_weights);
        return;
    }
    mesh.skin_joints.clear();
    mesh.skin_weights.clear();
    mesh.skin_joints.reserve(mesh.positions.len());
    mesh.skin_weights.reserve(mesh.positions.len());
    for pos in &mesh.positions {
        let (j, w) = bind(pos);
        mesh.skin_joints.push(j);
        mesh.skin_weights.push(w);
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

/// Prepare native glTF exports and device estimates without copying static scenes.
/// Explicit bpy exports have their own opt-in baking policy to match Blender.
pub fn scene_for_glb(scene: &Scene) -> std::borrow::Cow<'_, Scene> {
    if scene
        .animations
        .iter()
        .any(|t| matches!(t.channel, AnimChannel::IkTarget { .. }))
    {
        std::borrow::Cow::Owned(bake_ik_to_bone_tracks(scene))
    } else {
        std::borrow::Cow::Borrowed(scene)
    }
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

#[cfg(test)]
mod tests {
    use super::*;
    use neoblender_ir::{Bone, Transform};

    #[test]
    fn bind_weights_match_stable_sort_for_ties_flat_bones_and_transformed_rigs() {
        fn reference(mesh: &mut TriMesh, rig: &Rig) {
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

        let mut seed = 97129u32;
        let mut rand = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed as f64 / u32::MAX as f64 - 0.5) * 20.0
        };
        let mut mesh = TriMesh::default();
        for _ in 0..2100 {
            mesh.positions.push([rand(), rand(), rand()]);
        }
        mesh.positions
            .extend([[4., -3., 7.], [1e100, -1e100, 1.], [2e4, -2e5, 3e4]]);
        for count in [1, 2, 3, 4, 5, 6, 7, 8, 27, 128] {
            let mut bones = Vec::new();
            for i in 0..count {
                let head = if i < 6 { [0.; 3] } else { [rand(), rand(), rand()] };
                let tail = if i < 6 || i % 7 == 0 {
                    head
                } else {
                    [rand(), rand(), rand()]
                };
                bones.push(Bone {
                    name: i.to_string(),
                    parent: None,
                    head,
                    tail,
                    roll_deg: 0.,
                });
            }
            let rig = Rig {
                id: "sample".into(),
                origin: Transform {
                    translation: [4., -3., 7.],
                    rotation_deg: [-23., 41., 53.],
                    scale: [0.5, 1., 2.],
                },
                bones,
            };
            let mut expected = mesh.clone();
            reference(&mut expected, &rig);
            compute_auto_skin_weights(&mut mesh, &rig);
            assert_eq!(mesh.skin_joints, expected.skin_joints);
            assert_eq!(mesh.skin_weights, expected.skin_weights);
            if count >= 4 {
                assert_eq!(mesh.skin_joints[2100], [0, 1, 2, 3]);
            }
        }
    }

    #[test]
    fn shared_bounds_follow_each_transform_and_in_place_edit() {
        let mut scene = Scene::new();
        let mut mesh = TriMesh::default();
        mesh.positions = (0..65).map(|i| [i as f64, i as f64 * 0.5, (i % 3) as f64]).collect();
        scene.meshes.insert("shape".into(), mesh);
        for (i, id) in ["one", "two", "hidden"].into_iter().enumerate() {
            scene.objects.insert(
                id.into(),
                neoblender_ir::SceneObject {
                    id: id.into(),
                    mesh_id: "shape".into(),
                    material_id: "studio_clay".into(),
                    transform: Transform {
                        translation: [i as f64 * 120., 2., 3.],
                        scale: [if i == 1 { -0.5 } else { 1.0 }, 2., 1.],
                        rotation_deg: [0., i as f64 * 20., 30.],
                    },
                    parent: None,
                    visible: i != 2,
                    collection: "all".into(),
                    tags: vec![],
                    rig_attach: None,
                },
            );
        }
        for x in [64., 85.] {
            scene.meshes.get_mut("shape").unwrap().positions[64][0] = x;
            let ev = evaluate_frame(&scene, 0.);
            assert_eq!(ev.object_aabb.len(), 2);
            let mut expected = Aabb::EMPTY;
            for id in ["one", "two"] {
                let bounds = scene.meshes["shape"].aabb().transform(&ev.object_world[id]);
                assert_eq!(ev.object_aabb[id], bounds);
                expected = expected.merge(&bounds);
            }
            assert_eq!(ev.scene_aabb, expected);
        }
    }

    fn chain_scene(
        bones: &[(&str, Option<&str>, [f64; 3], [f64; 3])],
        tip: &str,
        chain: u32,
        target: [f64; 3],
    ) -> Scene {
        let mut scene = Scene::new();
        scene.rigs.insert(
            "arm".into(),
            Rig {
                id: "arm".into(),
                origin: Transform::IDENTITY,
                bones: bones
                    .iter()
                    .map(|&(name, parent, head, tail)| Bone {
                        name: name.into(),
                        parent: parent.map(Into::into),
                        head,
                        tail,
                        roll_deg: 0.0,
                    })
                    .collect(),
            },
        );
        scene.animations.push(AnimTrack {
            target_id: "arm".into(),
            channel: AnimChannel::IkTarget {
                tip_bone: tip.into(),
                chain,
            },
            keyframes: vec![Keyframe {
                frame: 0.0,
                value: target,
                easing: Easing::Linear,
            }],
        });
        scene
    }

    fn assert_tails(scene: &Scene, expected: &[(&str, [f64; 3])]) {
        let ev = evaluate_frame(scene, 0.0);
        for (bone, want) in expected {
            let (_, _, tail) = ev.bone_world[&("arm".to_string(), bone.to_string())];
            let err = (Vec3::from_array(tail) - Vec3::from_array(*want)).length();
            assert!(
                err < 1e-5,
                "{bone} tail {tail:?} vs Blender {want:?} ({:.4} mm)",
                err * 1e3
            );
        }
    }

    /// examples/03_robot_arm_ik.nb at frame 30 (whole chain incl. the root bone); Blender 5.3 joints.
    #[test]
    fn whole_chain_ik_matches_blender_legacy_solver() {
        let scene = chain_scene(
            &[
                ("base", None, [0.0, 0.0, 0.18], [0.0, 0.0, 0.55]),
                ("upper", Some("base"), [0.0, 0.0, 0.55], [0.0, 0.0, 1.25]),
                ("forearm", Some("upper"), [0.0, 0.0, 1.25], [0.0, 0.65, 1.25]),
            ],
            "forearm",
            0,
            [0.550000011920929, 0.6499999761581421, 0.41999998688697815],
        );
        assert_tails(
            &scene,
            &[
                ("base", [0.1242886409163475, 0.07782147824764252, 0.5197001099586487]),
                ("upper", [0.5000941157341003, 0.39693230390548706, 1.0166292190551758]),
                ("forearm", [0.5499997735023499, 0.6499997973442078, 0.4200001358985901]),
            ],
        );
    }

    /// Round-15 bpy acceptance case (chain_count=2, base stays upright) at frame 40 of both trajectories.
    #[test]
    fn chain_count_ik_matches_blender_legacy_solver() {
        let bones = [
            ("base", None, [0.0, 0.0, 0.0], [0.0, 0.0, 0.4]),
            ("upper", Some("base"), [0.0, 0.0, 0.4], [0.0, 0.0, 1.2]),
            ("forearm", Some("upper"), [0.0, 0.0, 1.2], [0.0, 0.7, 1.2]),
        ];
        assert_tails(
            &chain_scene(&bones, "forearm", 2, [0.5, 0.5, 0.8999999761581421]),
            &[
                ("base", [0.0, 0.0, 0.4]),
                ("upper", [0.22061289846897125, -0.0848923847079277, 1.164279580116272]),
                ("forearm", [0.5, 0.4999999403953552, 0.8999999761581421]),
            ],
        );
        assert_tails(
            &chain_scene(&bones, "forearm", 2, [0.5, 0.5, 0.6000000238418579]),
            &[
                ("upper", [0.29820162057876587, 0.09742901474237442, 1.1359235048294067]),
                ("forearm", [0.5, 0.5, 0.5999998450279236]),
            ],
        );
    }
}
