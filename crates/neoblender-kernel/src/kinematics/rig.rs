//! Index rig inputs once per evaluation or export. FK, limits, poles and
//! legacy IK use the same solver in previews and in a baked clip.
use super::{
    apply_limits, auto_pole_angle, build_ik_trees, rig_rest_frames, solve_ik_tree, IkChainTarget, IkTree, Mat3, RigPose,
};
use neoblender_ir::{AnimChannel, AnimTrack, Constraint, Mat4, Quat, Rig, Vec3};
use std::collections::HashMap;

type Name<'s> = (&'s str, &'s str);
type Limits = ([f64; 3], [f64; 3]);

#[derive(Default)]
pub(super) struct RigInputs<'s> {
    rotations: HashMap<Name<'s>, &'s AnimTrack>,
    targets: HashMap<Name<'s>, (&'s AnimTrack, u32)>,
    limits: HashMap<Name<'s>, Limits>,
    poles: HashMap<Name<'s>, [f64; 3]>,
}

impl<'s> RigInputs<'s> {
    pub fn new(constraints: &'s [Constraint]) -> Self {
        let mut inputs = Self::default();
        for c in constraints {
            match c {
                Constraint::BoneLimitRotation {
                    rig_id,
                    bone,
                    min_deg,
                    max_deg,
                } => {
                    inputs.limits.insert((rig_id, bone), (*min_deg, *max_deg));
                }
                Constraint::IkPoleTarget { rig_id, tip_bone, pole } => {
                    inputs.poles.insert((rig_id, tip_bone), *pole);
                }
                _ => {}
            }
        }
        inputs
    }

    pub fn add(&mut self, track: &'s AnimTrack) {
        // The last nonempty track for each tip or bone wins.
        if track.keyframes.is_empty() {
            return;
        }
        match &track.channel {
            AnimChannel::BoneRotDeg { bone } => {
                self.rotations.insert((&track.target_id, bone), track);
            }
            AnimChannel::IkTarget { tip_bone, chain } => {
                self.targets.insert((&track.target_id, tip_bone), (track, *chain));
            }
            _ => {}
        }
    }
}

/// Reuse the indexed FK/IK inputs for multiple armatures. This only
/// evaluates bone transforms, independent of meshes, cameras and objects.
pub struct RigAnimation<'s> {
    inputs: RigInputs<'s>,
}

impl<'s> RigAnimation<'s> {
    pub fn new(scene: &'s neoblender_ir::Scene) -> Self {
        let mut inputs = RigInputs::new(&scene.constraints);
        for track in &scene.animations {
            inputs.add(track);
        }
        Self { inputs }
    }

    /// Visit one frame at a time, with world-space rest-to-pose deltas
    /// in bone-name order. The visitor can stop on any serialization error.
    pub fn visit<'r, E>(
        &self,
        rig: &'r Rig,
        frames: std::ops::RangeInclusive<u32>,
        mut visitor: impl FnMut(u32, &std::collections::BTreeMap<&'r str, Mat4>) -> Result<(), E>,
    ) -> Result<(), E> {
        let mut solver = RigSolver::new(rig, &self.inputs);
        let mut deltas = std::collections::BTreeMap::new();
        for frame in frames {
            if solver.solve_at(f64::from(frame)) {
                for (i, bone) in rig.bones.iter().enumerate() {
                    deltas.insert(bone.name.as_str(), solver.delta(i));
                }
            }
            visitor(frame, &deltas)?;
        }
        Ok(())
    }
}

struct Drive<'s> {
    track: Option<&'s AnimTrack>,
    limits: Option<Limits>,
    degrees: [f64; 3],
}

/// The topology, rest pose, pole angles and indexed animation channels are
/// independent of time. Keep them separate from the current world pose.
pub(super) struct RigSolver<'s> {
    pub parent: Vec<Option<usize>>,
    rest_head: Vec<Vec3>,
    rest_dir: Vec<Vec3>,
    bone_len: Vec<f64>,
    rest_frame: Vec<Mat3>,
    rig_rot: Mat3,
    drives: Vec<Drive<'s>>,
    target_tracks: Vec<&'s AnimTrack>,
    targets: Vec<IkChainTarget>,
    trees: Vec<IkTree>,
    solved: bool,
    pub head: Vec<Vec3>,
    pub tail: Vec<Vec3>,
    rot: Vec<Quat>,
}

impl<'s> RigSolver<'s> {
    pub fn new(rig: &Rig, inputs: &RigInputs<'s>) -> Self {
        let n = rig.bones.len();
        let rig_mat = rig.origin.to_mat4();
        let indices = rig
            .bones
            .iter()
            .enumerate()
            .map(|(i, b)| (b.name.as_str(), i))
            .collect();
        let (parent, rig_rot, rest_frame) = rig_rest_frames(rig, &indices);
        let mut rest_head = Vec::with_capacity(n);
        let mut rest_tail = Vec::with_capacity(n);
        let mut rest_dir = Vec::with_capacity(n);
        let mut bone_len = Vec::with_capacity(n);
        let mut drives = Vec::with_capacity(n);
        for b in &rig.bones {
            let key = (rig.id.as_str(), b.name.as_str());
            let head = rig_mat.transform_point(Vec3::from_array(b.head));
            let tail = rig_mat.transform_point(Vec3::from_array(b.tail));
            let d = tail - head;
            let len = d.length().max(1e-6);
            rest_head.push(head);
            rest_tail.push(tail);
            rest_dir.push(d / len);
            bone_len.push(len);
            drives.push(Drive {
                track: inputs.rotations.get(&key).copied(),
                limits: inputs.limits.get(&key).copied(),
                degrees: [0.; 3],
            });
        }
        let mut targets = Vec::new();
        let mut target_tracks = Vec::new();
        // Pose trees must see targets in bone index order, independent of
        // map iteration order and the order in which tracks were authored.
        for (tip, b) in rig.bones.iter().enumerate() {
            let key = (rig.id.as_str(), b.name.as_str());
            let Some(&(track, chain)) = inputs.targets.get(&key) else {
                continue;
            };
            if indices.get(key.1) != Some(&tip) {
                continue;
            }
            let pole = inputs.poles.get(&key).map(|&p| {
                let angle = auto_pole_angle(&parent, &rest_frame, &rest_head, &rest_tail, tip, chain);
                (Vec3::from_array(p), angle)
            });
            targets.push(IkChainTarget {
                tip,
                chain,
                position: Vec3::ZERO,
                pole,
            });
            target_tracks.push(track);
        }
        let trees = build_ik_trees(&parent, &targets);
        Self {
            parent,
            rest_head,
            rest_dir,
            bone_len,
            rest_frame,
            rig_rot,
            drives,
            target_tracks,
            targets,
            trees,
            solved: false,
            head: vec![Vec3::ZERO; n],
            tail: rest_tail,
            rot: vec![Quat::IDENTITY; n],
        }
    }

    /// Returns false for a hold. A repeated pose still gets a key in a
    /// dense clip, but needs no new iterative solve.
    pub fn solve_at(&mut self, frame: f64) -> bool {
        let mut changed = !self.solved;
        for drive in &mut self.drives {
            let mut deg = drive.track.and_then(|t| t.sample(frame)).unwrap_or([0.; 3]);
            if let Some((lo, hi)) = drive.limits {
                apply_limits(&mut deg, &lo, &hi);
            }
            changed |= drive.degrees != deg;
            drive.degrees = deg;
        }
        for (target, track) in self.targets.iter_mut().zip(&self.target_tracks) {
            let pos = Vec3::from_array(track.sample(frame).unwrap());
            changed |= target.position != pos;
            target.position = pos;
        }
        if !changed {
            return false;
        }
        // FK is an absolute evaluation from rest, never incremental.
        self.head.copy_from_slice(&self.rest_head);
        self.rot.fill(Quat::IDENTITY);
        for (i, drive) in self.drives.iter().enumerate() {
            let local = Quat::from_euler_xyz_deg(drive.degrees);
            let rotation = if let Some(pi) = self.parent[i] {
                let p_rot = self.rot[pi];
                let rel_head = self.rest_head[i] - self.rest_head[pi];
                self.head[i] = self.head[pi] + p_rot.rotate_vec3(rel_head);
                p_rot.mul(local).normalized()
            } else {
                local
            };
            self.rot[i] = rotation;
            self.tail[i] = self.head[i] + rotation.rotate_vec3(self.rest_dir[i]) * self.bone_len[i];
        }
        let mut pose = RigPose {
            head: &mut self.head,
            tail: &mut self.tail,
            rot: &mut self.rot,
        };
        for tree in &self.trees {
            solve_ik_tree(
                tree,
                &self.targets,
                &self.parent,
                &self.rest_frame,
                &self.bone_len,
                self.rig_rot,
                &mut pose,
            );
        }
        self.solved = true;
        true
    }

    pub fn delta(&self, i: usize) -> Mat4 {
        Mat4::from_translation(self.head[i])
            .mul(&self.rot[i].to_mat4())
            .mul(&Mat4::from_translation(-self.rest_head[i]))
    }
}
