use crate::math::{Aabb, Mat4, Quat};
use crate::scene::Transform;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Timeline {
    pub fps: f64,
    pub start_frame: u32,
    pub end_frame: u32,
}

impl Default for Timeline {
    fn default() -> Self {
        Self {
            fps: 30.0,
            start_frame: 0,
            end_frame: 0,
        }
    }
}

impl Timeline {
    /// Inclusive frame count, saturating only for the full 0..=u32::MAX range.
    pub fn frame_count(&self) -> u32 {
        self.end_frame.saturating_sub(self.start_frame).saturating_add(1)
    }

    /// Exact inclusive count, including timelines spanning all 32-bit frame indices.
    pub fn frame_count_u64(&self) -> u64 {
        u64::from(self.end_frame.saturating_sub(self.start_frame)) + 1
    }

    /// Validate a dense pose export before constructing or serializing
    /// any keys. Count each participating bone once per inclusive frame.
    pub fn check_bone_samples(&self, bones: u64, purpose: &str) -> Result<(), String> {
        const MAX_KEYS: u64 = 1 << 20;
        let frames = self.frame_count_u64();
        if frames.saturating_mul(bones) > MAX_KEYS {
            return Err(format!(
                "{purpose} exceeds {MAX_KEYS} bone samples ({frames} frames × {bones} bones). Shorten the timeline or split the clip"
            ));
        }
        Ok(())
    }

    /// Equally spaced sample times including both ends, without expanding the
    /// timeline. Zero or one requested sample yields just the first frame.
    /// A reversed or empty interval holds its first pose for every sample.
    pub fn sample_times(&self, count: usize) -> impl ExactSizeIterator<Item = f64> {
        let start = f64::from(self.start_frame);
        let duration = f64::from(self.end_frame.saturating_sub(self.start_frame));
        let last = count.saturating_sub(1).max(1) as f64;
        (0..count.max(1)).map(move |i| start + duration * (i as f64 / last))
    }

    pub fn duration_sec(&self) -> f64 {
        let fps = if self.fps.is_finite() && self.fps > 0.0 {
            self.fps
        } else {
            1.
        };
        f64::from(self.end_frame.saturating_sub(self.start_frame)) / fps
    }

    pub fn is_animated(&self) -> bool {
        self.end_frame > self.start_frame
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Easing {
    Linear,
    EaseIn,
    EaseOut,
    EaseInOut,
    CubicInOut,
    Spring {
        stiffness: f64,
        damping: f64,
    },
    Bounce,
    Step,
    Bezier {
        x1: f64,
        y1: f64,
        x2: f64,
        y2: f64,
    },
    /// C1 Catmull-Rom cubic Hermite spline across neighboring keyframes.
    CatmullRom,
    /// Shortest-arc quaternion SLERP for Euler-degree rotation tracks.
    Slerp,
}

impl Default for Easing {
    fn default() -> Self {
        Self::CubicInOut
    }
}

impl Easing {
    pub fn from_name(name: &str) -> Self {
        Self::try_from_name(name).unwrap_or_default()
    }

    pub fn try_from_name(name: &str) -> Option<Self> {
        Some(match name.to_ascii_lowercase().as_str() {
            "linear" => Self::Linear,
            "ease_in" | "in" => Self::EaseIn,
            "ease_out" | "out" => Self::EaseOut,
            "ease_in_out" | "in_out" | "smooth" => Self::EaseInOut,
            "bezier" => Self::Bezier {
                x1: 1.0 / 3.0,
                y1: 0.0,
                x2: 2.0 / 3.0,
                y2: 1.0,
            },
            "cubic_in_out" | "cubic" => Self::CubicInOut,
            "elastic" | "spring" => Self::Spring {
                stiffness: 12.0,
                damping: 0.7,
            },
            "bounce" => Self::Bounce,
            "step" | "constant" => Self::Step,
            "catmull_rom" | "spline" | "hermite" => Self::CatmullRom,
            "slerp" | "quat" => Self::Slerp,
            _ => return None,
        })
    }

    pub fn eval(&self, raw_t: f64) -> f64 {
        let t = raw_t.clamp(0.0, 1.0);
        match *self {
            Self::Linear => t,
            Self::EaseIn => t * t,
            Self::EaseOut => 1.0 - (1.0 - t) * (1.0 - t),
            Self::EaseInOut => t * t * (3.0 - 2.0 * t),
            Self::CubicInOut => {
                if t < 0.5 {
                    4.0 * t * t * t
                } else {
                    1.0 - (-2.0 * t + 2.0).powi(3) * 0.5
                }
            }
            Self::Spring { stiffness, damping } => {
                if t >= 1.0 {
                    1.0
                } else {
                    let w = stiffness.max(1.0);
                    let d = damping.clamp(0.1, 2.0);
                    1.0 - (-d * w * t).exp() * (w * (1.0 - d * d * 0.25).max(0.05).sqrt() * t).cos()
                }
            }
            Self::Bounce => {
                let n1 = 7.5625;
                let d1 = 2.75;
                if t < 1.0 / d1 {
                    n1 * t * t
                } else if t < 2.0 / d1 {
                    let u = t - 1.5 / d1;
                    n1 * u * u + 0.75
                } else if t < 2.5 / d1 {
                    let u = t - 2.25 / d1;
                    n1 * u * u + 0.9375
                } else {
                    let u = t - 2.625 / d1;
                    n1 * u * u + 0.984375
                }
            }
            Self::Step => {
                if t < 1.0 {
                    0.0
                } else {
                    1.0
                }
            }
            Self::Bezier { x1, y1, x2, y2 } => {
                // Solve cubic bezier x(u) = t using Newton-Raphson, then evaluate y(u)
                let mut u = t;
                for _ in 0..6 {
                    let inv = 1.0 - u;
                    let x = 3.0 * inv * inv * u * x1 + 3.0 * inv * u * u * x2 + u * u * u;
                    let dx = 3.0 * inv * inv * x1 + 6.0 * inv * u * (x2 - x1) + 3.0 * u * u * (1.0 - x2);
                    if dx.abs() < 1e-8 {
                        break;
                    }
                    u = (u - (x - t) / dx).clamp(0.0, 1.0);
                }
                let inv = 1.0 - u;
                3.0 * inv * inv * u * y1 + 3.0 * inv * u * u * y2 + u * u * u
            }
            Self::CatmullRom | Self::Slerp => t,
        }
    }
}

/// Out-of-range keyframe extrapolation behavior.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Extrapolation {
    #[default]
    Clamp,
    Cycle,
    PingPong,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Keyframe {
    pub frame: f64,
    pub value: [f64; 3],
    #[serde(default)]
    pub easing: Easing,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AnimChannel {
    Translation,
    RotationDeg,
    Scale,
    CameraPos,
    CameraTarget,
    /// Focal length in millimetres, focus distance in scene units
    /// and dimensionless f-number. Each uses the first component.
    CameraLens,
    CameraFocus,
    CameraFstop,
    BoneRotDeg {
        bone: String,
    },
    /// IK target for the chain ending at `tip_bone`. `chain` = number of bones the solver may rotate, counted
    /// from the tip up (Blender's `chain_count`); 0 = the whole chain up to the root.
    IkTarget {
        tip_bone: String,
        #[serde(default, skip_serializing_if = "is_zero")]
        chain: u32,
    },
}

impl AnimChannel {
    pub fn is_camera(&self) -> bool {
        matches!(
            self,
            Self::CameraPos | Self::CameraTarget | Self::CameraLens | Self::CameraFocus | Self::CameraFstop
        )
    }
}

fn is_zero(v: &u32) -> bool {
    *v == 0
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnimTrack {
    pub target_id: String,
    pub channel: AnimChannel,
    pub keyframes: Vec<Keyframe>,
}

impl crate::Scene {
    /// Rigs needing a dense IK bake. Count every affected bone once, even
    /// when several effectors share a chain. Unrelated rigs and sparse object
    /// tracks do not consume the budget.
    pub fn ik_bake_rigs(&self) -> Result<std::collections::BTreeSet<&str>, String> {
        let mut ids = std::collections::BTreeSet::new();
        if self.rigs.is_empty() {
            return Ok(ids);
        }
        let mut bones = 0u64;
        for track in &self.animations {
            if !matches!(track.channel, AnimChannel::IkTarget { .. }) || track.keyframes.is_empty() {
                continue;
            }
            let Some(rig) = self.rigs.get(&track.target_id) else {
                continue;
            };
            if !rig.bones.is_empty() && ids.insert(track.target_id.as_str()) {
                bones = bones.saturating_add(rig.bones.len() as u64);
            }
        }
        self.timeline.check_bone_samples(bones, "IK bake")?;
        Ok(ids)
    }
}

impl AnimTrack {
    pub fn sample(&self, frame: f64) -> Option<[f64; 3]> {
        self.sample_extrapolated(frame, Extrapolation::Clamp)
    }

    pub fn sample_extrapolated(&self, frame: f64, extrap: Extrapolation) -> Option<[f64; 3]> {
        if self.keyframes.is_empty() {
            return None;
        }
        let n = self.keyframes.len();
        if n == 1 {
            return Some(self.keyframes[0].value);
        }
        let f_start = self.keyframes[0].frame;
        let f_end = self.keyframes[n - 1].frame;
        let f = match extrap {
            Extrapolation::Clamp => frame,
            Extrapolation::Cycle => {
                let dur = (f_end - f_start).max(1e-9);
                f_start + (frame - f_start).rem_euclid(dur)
            }
            Extrapolation::PingPong => {
                let dur = (f_end - f_start).max(1e-9);
                let period = 2.0 * dur;
                let m = (frame - f_start).rem_euclid(period);
                if m <= dur {
                    f_start + m
                } else {
                    f_end - (m - dur)
                }
            }
        };
        if f <= f_start {
            return Some(self.keyframes[0].value);
        }
        if f >= f_end {
            return Some(self.keyframes[n - 1].value);
        }
        // Binary search for segment [i, i+1] containing `f`
        let idx = self.keyframes.partition_point(|k| k.frame <= f);
        let i = idx.saturating_sub(1).min(n - 2);
        let k0 = &self.keyframes[i];
        let k1 = &self.keyframes[i + 1];
        let span = (k1.frame - k0.frame).max(1e-9);
        let raw_t = ((f - k0.frame) / span).clamp(0.0, 1.0);

        match k0.easing {
            // The key search already selected [k0.frame, k1.frame). Even
            // k1.frame.next_down() can round to 1.0 after normalization.
            Easing::Step => Some(k0.value),
            Easing::CatmullRom => {
                let km1 = if i > 0 { &self.keyframes[i - 1] } else { k0 };
                let kp2 = if i + 2 < n { &self.keyframes[i + 2] } else { k1 };
                let t = raw_t;
                let t2 = t * t;
                let t3 = t2 * t;
                let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
                let h10 = t3 - 2.0 * t2 + t;
                let h01 = -2.0 * t3 + 3.0 * t2;
                let h11 = t3 - t2;
                let dt0 = (k1.frame - km1.frame).max(1e-9);
                let dt1 = (kp2.frame - k0.frame).max(1e-9);
                let mut out = [0.0; 3];
                for c in 0..3 {
                    let m0 = if i > 0 {
                        (k1.value[c] - km1.value[c]) * (span / dt0)
                    } else {
                        k1.value[c] - k0.value[c]
                    };
                    let m1 = if i + 2 < n {
                        (kp2.value[c] - k0.value[c]) * (span / dt1)
                    } else {
                        k1.value[c] - k0.value[c]
                    };
                    out[c] = h00 * k0.value[c] + h10 * m0 + h01 * k1.value[c] + h11 * m1;
                }
                Some(out)
            }
            Easing::Slerp => {
                let q0 = Quat::from_euler_xyz_deg(k0.value);
                let q1 = Quat::from_euler_xyz_deg(k1.value);
                Some(q0.slerp(q1, raw_t).to_euler_xyz_deg())
            }
            _ => {
                let t = k0.easing.eval(raw_t);
                Some([
                    k0.value[0] + (k1.value[0] - k0.value[0]) * t,
                    k0.value[1] + (k1.value[1] - k0.value[1]) * t,
                    k0.value[2] + (k1.value[2] - k0.value[2]) * t,
                ])
            }
        }
    }
}

/// Apply the same component limits in evaluation and export. DSL input
/// is checked up front. Invalid axes in raw IR are left unconstrained.
pub fn apply_axis_limits(values: &mut [f64], lo: &[f64; 3], hi: &[f64; 3]) {
    for ((v, &low), &high) in values.iter_mut().zip(lo).zip(hi) {
        if low.is_finite() && high.is_finite() && low <= high {
            *v = v.clamp(low, high);
        }
    }
}

fn default_aim_axis() -> [f64; 3] {
    [0.0, 1.0, 0.0]
}
fn default_up_axis() -> [f64; 3] {
    [0.0, 0.0, 1.0]
}
fn default_one() -> f64 {
    1.0
}

/// Object and rig animation constraints evaluated each frame after kinematics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Constraint {
    /// Orient an object so its local `aim_axis` points toward another object's world origin.
    LookAt {
        object_id: String,
        target_id: String,
        #[serde(default = "default_aim_axis")]
        aim_axis: [f64; 3],
        #[serde(default = "default_up_axis")]
        up_axis: [f64; 3],
        #[serde(default = "default_one")]
        influence: f64,
    },
    /// Copy world translation from `target_id` with an optional world offset.
    CopyLocation {
        object_id: String,
        target_id: String,
        #[serde(default)]
        offset: [f64; 3],
        #[serde(default = "default_one")]
        influence: f64,
    },
    /// Copy world rotation from `target_id` (SLERP weighted by `influence`).
    CopyRotation {
        object_id: String,
        target_id: String,
        #[serde(default = "default_one")]
        influence: f64,
    },
    /// Clamp an object's world translation to `[min, max]`.
    LimitLocation {
        object_id: String,
        min: [f64; 3],
        max: [f64; 3],
    },
    /// Clamp a rig bone's local Euler rotation (degrees) to `[min_deg, max_deg]`.
    BoneLimitRotation {
        rig_id: String,
        bone: String,
        min_deg: [f64; 3],
        max_deg: [f64; 3],
    },
    /// Explicit world-space pole target controlling the bend plane of an IK chain.
    IkPoleTarget {
        rig_id: String,
        tip_bone: String,
        pole: [f64; 3],
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Bone {
    pub name: String,
    pub parent: Option<String>,
    pub head: [f64; 3],
    pub tail: [f64; 3],
    #[serde(default)]
    pub roll_deg: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Rig {
    pub id: String,
    #[serde(default)]
    pub origin: Transform,
    pub bones: Vec<Bone>,
}

/// Bone delta transform, head and tail in world space by (rig, bone).
pub type BoneTransforms = BTreeMap<(String, String), (Mat4, [f64; 3], [f64; 3])>;

/// Animated lens settings at one frame. Leave unkeyed fields unset
/// so edits to the camera's static values still take effect.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CameraOptics {
    pub lens_mm: Option<f64>,
    pub focus_distance: Option<f64>,
    pub fstop: Option<f64>,
}

impl CameraOptics {
    /// Scalar tracks use the first keyframe component. Ignore invalid
    /// imported samples rather than producing a degenerate projection.
    pub fn sample_track(&mut self, track: &AnimTrack, frame: f64) {
        let slot = match track.channel {
            AnimChannel::CameraLens => &mut self.lens_mm,
            AnimChannel::CameraFocus => &mut self.focus_distance,
            AnimChannel::CameraFstop => &mut self.fstop,
            _ => return,
        };
        if let Some([value, _, _]) = track.sample(frame) {
            if value > 0. && value.is_finite() {
                *slot = Some(value);
            }
        }
    }

    pub fn apply(&self, camera: &mut crate::Camera) {
        if let Some(value) = self.lens_mm {
            camera.lens_mm = value;
        }
        if let Some(value) = self.focus_distance {
            camera.dof_focus_dist = Some(value);
        }
        if let Some(value) = self.fstop {
            camera.dof_fstop = Some(value);
        }
    }
}

/// Snapshot of evaluated world-space state at a given animation frame.
#[derive(Debug, Clone, Default)]
pub struct EvaluatedFrame {
    pub frame: f64,
    pub object_world: BTreeMap<String, Mat4>,
    pub object_aabb: BTreeMap<String, Aabb>,
    pub bone_world: BoneTransforms,
    pub camera_pos: [f64; 3],
    pub camera_target: [f64; 3],
    pub camera_optics: CameraOptics,
    pub scene_aabb: Aabb,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stepped_track(channel: AnimChannel, start: f64, cut: f64) -> AnimTrack {
        AnimTrack {
            target_id: "hero".into(),
            channel,
            keyframes: vec![
                Keyframe {
                    frame: start,
                    value: [24., -3., 2.],
                    easing: Easing::Step,
                },
                Keyframe {
                    frame: cut,
                    value: [96., 5., -8.],
                    easing: Easing::Linear,
                },
            ],
        }
    }

    #[test]
    fn scalar_lens_step_holds_until_the_last_key() {
        let track = stepped_track(AnimChannel::CameraLens, 0.3, 1.);
        let mut optics = CameraOptics::default();
        optics.sample_track(&track, 1_f64.next_down());
        assert_eq!(optics.lens_mm, Some(24.));
        optics.sample_track(&track, 1.);
        assert_eq!(optics.lens_mm, Some(96.));
    }

    #[test]
    fn vector_step_holds_until_the_interior_key_then_interpolates() {
        let mut track = stepped_track(AnimChannel::CameraPos, 0.15, 0.5);
        track.keyframes.push(Keyframe {
            frame: 1.,
            value: [144., 15., 16.],
            easing: Easing::Linear,
        });
        assert_eq!(track.sample(0.5_f64.next_down()), Some([24., -3., 2.]));
        assert_eq!(track.sample(0.5), Some([96., 5., -8.]));
        assert_eq!(track.sample(0.75), Some([120., 10., 4.]));
    }
}
