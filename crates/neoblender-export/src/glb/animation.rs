//! glTF puts every channel in a clip on the same seconds clock. Sample
//! curves on their original frame axis, then rebase at the timeline start.
//! Clipping the control points themselves changes eased and spline motion.
use neoblender_ir::{
    apply_axis_limits, AnimChannel, AnimTrack, Camera, Constraint, Easing, Keyframe, Quat, Scene, Timeline, Transform,
};
use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
};

pub(super) const MAX_CAMERA_SAMPLES: usize = 1 << 20;

/// Both camera transforms and field of view can require dense sampling.
/// Reject a pathological range before allocating or stepping through it.
pub(crate) fn camera_samples(timeline: &Timeline) -> Result<usize, String> {
    let n = timeline.frame_count_u64();
    if n > MAX_CAMERA_SAMPLES as u64 {
        return Err(format!(
            "GLB camera animation exceeds {MAX_CAMERA_SAMPLES} frames. Shorten the timeline"
        ));
    }
    Ok(n as usize)
}

type Limits = ([f64; 3], [f64; 3]);

/// A native joint rotates in the world axes of the rest pose. A glTF
/// joint underneath a rotated armature rotates in armature axes.
#[derive(Default, Clone, Copy)]
pub(crate) struct Rotation {
    basis: Option<Quat>,
    limits: Option<Limits>,
}

impl Rotation {
    pub fn gltf(self, mut degrees: [f64; 3]) -> [f64; 4] {
        if let Some((lo, hi)) = self.limits {
            apply_axis_limits(&mut degrees, &lo, &hi);
        }
        let q = Quat::from_euler_xyz_deg(degrees);
        let q = match self.basis {
            Some(r) => r.conjugate().mul(q).mul(r),
            None => q,
        };
        super::quat_z_to_y(q)
    }

    // If linear motion hits a stop between two samples, preserve the
    // instant it gets there, including the leading and trailing holds.
    fn stops(self, a: &Keyframe, b: &Keyframe, from: f64, to: f64) -> Vec<f64> {
        let mut stops = Vec::new();
        if let Some((lo, hi)) = self.limits {
            for i in 0..3 {
                if lo[i] > hi[i] || b.value[i] == a.value[i] {
                    continue;
                }
                for v in [lo[i], hi[i]] {
                    let t = (v - a.value[i]) / (b.value[i] - a.value[i]);
                    let frame = a.frame + t * (b.frame - a.frame);
                    if frame > from && frame < to {
                        stops.push(frame);
                    }
                }
            }
            stops.sort_unstable_by(f64::total_cmp);
            stops.dedup();
        }
        stops
    }
}

pub(crate) struct Joints<'s> {
    basis: HashMap<&'s str, Quat>,
    limits: HashMap<(&'s str, &'s str), Limits>,
}

impl<'s> Joints<'s> {
    pub fn new(scene: &'s Scene) -> Self {
        let basis = scene
            .rigs
            .iter()
            .filter(|(_, rig)| rig.origin.rotation_deg != [0.; 3])
            .map(|(id, rig)| {
                (
                    id.as_str(),
                    Quat::from_euler_xyz_deg(rig.origin.rotation_deg).normalized(),
                )
            })
            .collect();
        let mut limits = HashMap::new();
        for c in &scene.constraints {
            if let Constraint::BoneLimitRotation {
                rig_id,
                bone,
                min_deg,
                max_deg,
            } = c
            {
                limits.insert((rig_id.as_str(), bone.as_str()), (*min_deg, *max_deg));
            }
        }
        Self { basis, limits }
    }

    fn joint(&self, id: &str, bone: &str) -> Rotation {
        Rotation {
            basis: self.basis.get(id).copied(),
            limits: self.limits.get(&(id, bone)).copied(),
        }
    }

    pub fn for_track(&self, tr: &AnimTrack) -> Rotation {
        if let AnimChannel::BoneRotDeg { bone } = &tr.channel {
            self.joint(&tr.target_id, bone)
        } else {
            Rotation::default()
        }
    }
}

pub(crate) struct Plan<'s> {
    pub joints: Joints<'s>,
    joint_starts: HashMap<(&'s str, &'s str), [f64; 3]>,
    pub tracks: Vec<Cow<'s, AnimTrack>>,
    pub poses: HashMap<&'s str, Transform>,
    cameras: HashMap<&'s str, [Option<usize>; 5]>,
    start: f64,
    end: Option<f64>,
    fps: f64,
}

/// Native DSL and baked IK tracks generally have strictly increasing times.
/// Normalize only imported or overlapping keys, keeping the last value.
pub(crate) fn ordered(track: &AnimTrack) -> Cow<'_, AnimTrack> {
    if track.keyframes.windows(2).all(|k| k[0].frame < k[1].frame) {
        return Cow::Borrowed(track);
    }
    let mut sorted = track.clone();
    sorted.keyframes.sort_by(|a, b| a.frame.total_cmp(&b.frame));
    sorted.keyframes.dedup_by(|later, earlier| {
        if earlier.frame == later.frame {
            std::mem::swap(earlier, later);
            true
        } else {
            false
        }
    });
    Cow::Owned(sorted)
}

impl<'s> Plan<'s> {
    pub fn new(scene: &'s Scene) -> Result<Self, String> {
        // Also reject oversized IK left intact by the infallible Rust
        // convenience helper instead of writing an apparently static clip.
        scene.ik_bake_rigs()?;
        let Timeline {
            start_frame,
            end_frame,
            fps,
        } = scene.timeline;
        if !fps.is_finite() || fps <= 0. {
            return Err("GLB animation requires a positive finite frame rate".into());
        }
        let mut plan = Self {
            joints: Joints::new(scene),
            joint_starts: HashMap::new(),
            tracks: Vec::with_capacity(scene.animations.len()),
            poses: HashMap::new(),
            cameras: HashMap::new(),
            start: start_frame as f64,
            // A bare IR scene can supply animation keys without a timeline.
            end: (end_frame != 0 || start_frame != 0).then_some(end_frame.max(start_frame) as f64),
            fps,
        };
        // As in the frame evaluator, the last nonempty track wins. glTF
        // disallows two samplers targeting the same node and path in one clip.
        let mut seen = HashSet::with_capacity(scene.animations.len());
        let mut selected = scene
            .animations
            .iter()
            .rev()
            .filter(|t| !t.keyframes.is_empty() && seen.insert((t.target_id.as_str(), &t.channel)))
            .collect::<Vec<_>>();
        selected.reverse();
        for tr in selected {
            if tr
                .keyframes
                .iter()
                .any(|k| !k.frame.is_finite() || !k.value.iter().all(|v| v.is_finite()))
            {
                return Err(format!("GLB animation '{}' has a non-finite key", tr.target_id));
            }
            let id = tr.target_id.as_str();
            let track = ordered(tr);
            match tr.channel {
                AnimChannel::CameraPos
                | AnimChannel::CameraTarget
                | AnimChannel::CameraLens
                | AnimChannel::CameraFocus
                | AnimChannel::CameraFstop => {
                    let slot = match tr.channel {
                        AnimChannel::CameraPos => 0,
                        AnimChannel::CameraTarget => 1,
                        AnimChannel::CameraLens => 2,
                        AnimChannel::CameraFocus => 3,
                        AnimChannel::CameraFstop => 4,
                        _ => unreachable!(),
                    };
                    plan.cameras.entry(id).or_default()[slot] = Some(plan.tracks.len());
                    // The legacy motion verbs also address the active camera
                    // as "main". Optical tracks always require the exact id.
                    if slot < 2 && id == "main" {
                        if let Some(active) = scene.cameras.first() {
                            plan.cameras.entry(&active.id).or_default()[slot] = Some(plan.tracks.len());
                        }
                    }
                }
                AnimChannel::Translation | AnimChannel::RotationDeg | AnimChannel::Scale => {
                    if let Some(obj) = scene.objects.get(id) {
                        let pose = plan.poses.entry(id).or_insert(obj.transform);
                        let v = track.sample(plan.start).unwrap();
                        match tr.channel {
                            AnimChannel::Translation => pose.translation = v,
                            AnimChannel::RotationDeg => pose.rotation_deg = v,
                            _ => pose.scale = v,
                        }
                    }
                }
                AnimChannel::BoneRotDeg { ref bone } => {
                    plan.joint_starts
                        .insert((id, bone.as_str()), track.sample(plan.start).unwrap());
                }
                AnimChannel::IkTarget { .. } => {}
            }
            plan.tracks.push(track);
        }
        Ok(plan)
    }

    pub fn joint_rotation(&self, id: &str, bone: &str) -> [f64; 4] {
        let degrees = self.joint_starts.get(&(id, bone)).copied().unwrap_or([0.; 3]);
        self.joints.joint(id, bone).gltf(degrees)
    }

    pub fn camera(&self, cam: &Camera) -> [Option<&AnimTrack>; 5] {
        self.cameras
            .get(cam.id.as_str())
            .copied()
            .unwrap_or_default()
            .map(|i| i.map(|i| self.tracks[i].as_ref()))
    }

    pub fn seconds(&self, frame: f64) -> Result<f32, String> {
        let time = ((frame - self.start) / self.fps) as f32;
        if time.is_finite() && time >= 0. && (frame == self.start || time > 0.) {
            Ok(time)
        } else {
            Err("GLB animation time is outside the supported seconds range".into())
        }
    }

    pub(super) fn samples(&self, track: &AnimTrack, rotation: bool) -> Result<Samples, String> {
        let keys = &track.keyframes;
        let end = self.end.unwrap_or_else(|| keys.last().unwrap().frame.max(self.start));
        let step = keys.len() > 1 && keys[..keys.len() - 1].iter().all(|k| matches!(k.easing, Easing::Step));
        let joint = self.joints.for_track(track);
        let mut out = Samples {
            interpolation: if step { "STEP" } else { "LINEAR" },
            points: Vec::with_capacity(keys.len().min(1 << 20)),
        };
        out.push(0., track.sample(self.start).unwrap())?;
        // Keep authored keys inside the clip and exact values at both cuts.
        // A static hold before the first or after the last key is explicit.
        if keys[0].frame > self.start && keys[0].frame < end {
            out.push(self.seconds(keys[0].frame)?, keys[0].value)?;
        }
        for pair in keys.windows(2) {
            let (a, b) = (&pair[0], &pair[1]);
            let lo = a.frame.max(self.start);
            let hi = b.frame.min(end);
            if hi <= lo {
                continue;
            }
            let time = self.seconds(hi)?;
            let delta = if rotation {
                (0..3).map(|i| (b.value[i] - a.value[i]).abs()).fold(0., f64::max)
            } else {
                0.
            };
            let linear = matches!(a.easing, Easing::Linear);
            if matches!(a.easing, Easing::Step) {
                if !step && hi == b.frame && time > 0. {
                    // glTF has one interpolation mode per sampler. Keep the
                    // outgoing value until the last instant before this jump.
                    let hold = f32::from_bits(time.to_bits() - 1);
                    if hold > out.points.last().unwrap().0 {
                        out.push(hold, a.value)?;
                    }
                }
            } else if !linear || delta > 60. || joint.limits.is_some() {
                let span = hi - lo;
                let steps = if linear && delta <= 60. {
                    1
                } else {
                    (span.ceil() as usize)
                        .max((delta / 25.).ceil() as usize)
                        .clamp(if linear { 1 } else { 8 }, 4096)
                };
                let stops = if linear { joint.stops(a, b, lo, hi) } else { Vec::new() };
                let mut stops = stops.into_iter().peekable();
                for i in 1..=steps {
                    let f = if i == steps {
                        hi
                    } else {
                        lo + span * (i as f64 / steps as f64)
                    };
                    while let Some(stop) = stops.next_if(|&s| s <= f) {
                        out.push(self.seconds(stop)?, track.sample(stop).unwrap())?;
                    }
                    if i < steps {
                        out.push(self.seconds(f)?, track.sample(f).unwrap())?;
                    }
                }
            }
            let value = if hi == b.frame {
                b.value
            } else {
                track.sample(hi).unwrap()
            };
            out.push(time, value)?;
        }
        if end > self.start && (keys[0].frame >= end || keys.last().unwrap().frame < end) {
            out.push(self.seconds(end)?, track.sample(end).unwrap())?;
        }
        Ok(out)
    }
}

pub(super) struct Samples {
    pub interpolation: &'static str,
    pub points: Vec<(f32, [f64; 3])>,
}

impl Samples {
    fn push(&mut self, time: f32, value: [f64; 3]) -> Result<(), String> {
        if let Some(prev) = self.points.last_mut() {
            if time <= prev.0 {
                // Preserve strict f32 time ordering even on a very long clip.
                prev.1 = value;
                return Ok(());
            }
        }
        if self.points.len() >= 1 << 22 {
            return Err("too many GLB animation samples in one channel".into());
        }
        self.points.push((time, value));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(frame: f64, x: f64, easing: Easing) -> Keyframe {
        Keyframe {
            frame,
            value: [x, 0., 0.],
            easing,
        }
    }

    fn track(keyframes: Vec<Keyframe>) -> AnimTrack {
        AnimTrack {
            target_id: "joint".into(),
            channel: AnimChannel::BoneRotDeg { bone: "elbow".into() },
            keyframes,
        }
    }

    #[test]
    fn linear_joint_inserts_exact_stops_at_both_rotation_limits() {
        let mut scene = Scene::new();
        scene.timeline = Timeline {
            fps: 1.,
            start_frame: 2,
            end_frame: 8,
        };
        scene.constraints.push(Constraint::BoneLimitRotation {
            rig_id: "arm".into(),
            bone: "elbow".into(),
            min_deg: [-3.5; 3],
            max_deg: [7.; 3],
        });
        let tr = AnimTrack {
            target_id: "arm".into(),
            channel: AnimChannel::BoneRotDeg { bone: "elbow".into() },
            keyframes: vec![key(0., -20., Easing::Linear), key(10., 40., Easing::Linear)],
        };
        let plan = Plan::new(&scene).unwrap();
        let values = plan.samples(&tr, true).unwrap();
        assert_eq!(
            values.points.iter().map(|(t, _)| *t).collect::<Vec<_>>(),
            [0., 0.75, 2.5, 6.]
        );
        let axis = plan.joints.for_track(&tr);
        for ((_, v), angle) in values.points.into_iter().zip([-3.5, -3.5, 7., 7.]) {
            assert!((axis.gltf(v)[0] - (angle * std::f64::consts::PI / 360.).sin()).abs() < 1e-8);
        }
    }

    #[test]
    fn clip_inside_a_curve_uses_original_parameter_and_timing() {
        let mut scene = Scene::new();
        scene.timeline = Timeline {
            start_frame: 60,
            end_frame: 84,
            fps: 24.,
        };
        let tr = track(vec![key(48., 0., Easing::CubicInOut), key(96., 180., Easing::Linear)]);
        let plan = Plan::new(&scene).unwrap();
        let baked = plan.samples(&tr, true).unwrap();
        assert_eq!(baked.interpolation, "LINEAR");
        assert_eq!(baked.points.len(), 25);
        for (i, (t, v)) in baked.points.iter().enumerate() {
            assert_eq!(*t, (i as f64 / 24.) as f32);
            assert_eq!(*v, tr.sample(60. + i as f64).unwrap());
        }
        assert_eq!(baked.points[0].1[0], 11.25);
        assert_eq!(baked.points[24].1[0], 168.75);
    }

    #[test]
    fn step_jump_does_not_drift_before_a_linear_leg() {
        let mut scene = Scene::new();
        scene.timeline = Timeline {
            start_frame: 30,
            end_frame: 90,
            fps: 30.,
        };
        let tr = track(vec![
            key(90., 3., Easing::Linear),
            key(30., 1., Easing::Step),
            key(60., 42., Easing::Linear),
            key(60., 2., Easing::Linear),
        ]);
        let plan = Plan::new(&scene).unwrap();
        let keys = plan.samples(&ordered(&tr), false).unwrap();
        assert_eq!(keys.points.len(), 4);
        assert_eq!(keys.points[1], (f32::from_bits(1f32.to_bits() - 1), [1., 0., 0.]));
        assert_eq!(keys.points[2], (1., [2., 0., 0.]));
        assert_eq!(keys.points[3], (2., [3., 0., 0.]));
    }

    #[test]
    fn clips_extend_static_holds_and_keep_the_default_ir_timeline_usable() {
        let mut scene = Scene::new();
        let tr = track(vec![key(5., 12., Easing::Linear), key(9., 24., Easing::Linear)]);
        let samples = Plan::new(&scene).unwrap().samples(&tr, false).unwrap();
        assert_eq!(samples.points.last().unwrap().0, 0.3);
        for (first, last) in [(0, 5), (40, 51), (2, 4), (9, 10)] {
            scene.timeline = Timeline {
                start_frame: first,
                end_frame: last,
                fps: 0.5,
            };
            let samples = Plan::new(&scene).unwrap().samples(&tr, false).unwrap();
            assert_eq!(
                samples.points,
                vec![
                    (0., tr.sample(first as f64).unwrap()),
                    ((last - first) as f32 * 2., tr.sample(last as f64).unwrap())
                ]
            );
        }
        scene.timeline.end_frame = u32::MAX;
        assert!(camera_samples(&scene.timeline).is_err());
        scene.timeline.fps = f64::INFINITY;
        assert!(Plan::new(&scene).is_err());
    }
}
