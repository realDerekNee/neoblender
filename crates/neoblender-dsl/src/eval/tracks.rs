//! Assemble one ordered animation track per target and channel.
//! Adjacent legs share a boundary. A later edit replaces just its own time span.
use super::{EvalArgs, SceneSession, Value};
use neoblender_ir::{AnimChannel, AnimTrack, Easing, Keyframe, Timeline};
use std::collections::HashMap;

// At an existing key, an implicit start continues the previous leg.
// A start supplied by the author replaces the value at that frame.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Start {
    Continue,
    Explicit,
}

#[derive(Clone, Debug, Default)]
pub(super) struct Index(Option<HashMap<(String, AnimChannel), usize>>);

impl Index {
    pub(super) fn clear(&mut self) {
        self.0 = None;
    }

    // A chain length is a property of a tip's whole track. Changing it
    // must neither create a second IK channel nor invalidate its index.
    fn key(id: &str, channel: &AnimChannel) -> (String, AnimChannel) {
        let mut c = channel.clone();
        if let AnimChannel::IkTarget { chain, .. } = &mut c {
            *chain = 0;
        }
        (id.to_owned(), c)
    }

    fn lookup(&mut self, tracks: &[AnimTrack], id: &str, channel: &AnimChannel) -> Option<usize> {
        if tracks.len() < 16 {
            return tracks.iter().position(|t| {
                t.target_id == id
                    && match (&t.channel, channel) {
                        (AnimChannel::IkTarget { tip_bone: a, .. }, AnimChannel::IkTarget { tip_bone: b, .. }) => {
                            a == b
                        }
                        _ => t.channel == *channel,
                    }
            });
        }
        let map = self.0.get_or_insert_with(|| {
            let mut map = HashMap::with_capacity(tracks.len());
            for (i, t) in tracks.iter().enumerate() {
                map.entry(Self::key(&t.target_id, &t.channel)).or_insert(i);
            }
            map
        });
        map.get(&Self::key(id, channel)).copied()
    }
}

impl EvalArgs {
    pub(super) fn track_start(&self, name: &str) -> Start {
        if self.kw.contains_key(name) {
            Start::Explicit
        } else {
            Start::Continue
        }
    }

    fn leg(
        &self,
        rest: [f64; 3],
        from: &str,
        short: &str,
        absolute: &str,
    ) -> Result<Option<([f64; 3], [f64; 3])>, String> {
        let key = match (self.kw.contains_key(short), self.kw.contains_key(absolute)) {
            (true, true) => return Err(format!("anim: choose either {short} or {absolute}")),
            (true, false) => short,
            (false, true) => absolute,
            (false, false) if self.kw.contains_key(from) => {
                return Err(format!("anim: {from} requires {short} or {absolute}"))
            }
            (false, false) => return Ok(None),
        };
        let start = self.kw.get(from).map(|v| v.as_vec3(from)).transpose()?.unwrap_or(rest);
        let value = self.kw[key].as_vec3(key)?;
        // move and rot are offsets. Both spellings of scale are targets.
        let end = if matches!(key, "move" | "rot") {
            std::array::from_fn(|i| start[i] + value[i])
        } else {
            value
        };
        if !start.into_iter().chain(end).all(f64::is_finite) {
            return Err(format!("anim: {key} needs finite endpoints"));
        }
        Ok(Some((start, end)))
    }

    pub(super) fn frames(&self, index: usize) -> Option<&Value> {
        self.kw
            .get("frames")
            .or_else(|| self.kw.get("frame"))
            .or_else(|| self.pos.get(index))
    }

    pub(super) fn timeline(&self) -> Result<Timeline, String> {
        fn frame(n: f64, field: &str) -> Result<u32, String> {
            if n.fract() != 0. || !(0.0..=u32::MAX as f64).contains(&n) {
                return Err(format!(
                    "timeline: {field} must be a whole frame between 0 and {}",
                    u32::MAX
                ));
            }
            Ok(n as u32)
        }
        let fps = self.f64_or(0, "fps", 30.0)?;
        if fps <= 0. {
            return Err("timeline: fps must be positive".into());
        }
        let start_frame = frame(self.f64_or(99, "start", 0.0)?, "start")?;
        let end_frame = if let Some(v) = self.kw.get("end") {
            frame(v.as_f64("end")?, "end")?
        } else {
            frame(self.f64_or(1, "frames", 120.)?, "frames")?
        };
        if start_frame > end_frame {
            return Err("timeline: end must be at or after start".into());
        }
        Ok(Timeline {
            fps,
            start_frame,
            end_frame,
        })
    }
}

impl SceneSession {
    // Parse every requested channel before touching the timeline. A typo
    // in one component must not silently produce a partial animation.
    pub(super) fn animate_object(&mut self, a: &EvalArgs, argc: usize) -> Result<Value, String> {
        if argc != a.pos.len() + a.kw.len() {
            return Err("anim: duplicate named argument".into());
        }
        if let Some(key) =
            a.kw.keys()
                .filter(|k| {
                    !matches!(
                        k.as_str(),
                        "target"
                            | "frame"
                            | "frames"
                            | "interpolation"
                            | "ease"
                            | "move"
                            | "from_pos"
                            | "to_pos"
                            | "rot"
                            | "from_rot"
                            | "to_rot"
                            | "scale"
                            | "from_scale"
                            | "to_scale"
                    )
                })
                .min()
        {
            return Err(format!(
                "anim: unknown argument '{key}'. Use move, rot, scale, to_pos, to_rot or to_scale"
            ));
        }
        if a.pos.len() > 2 || !a.pos.is_empty() && a.kw.contains_key("target") {
            return Err("anim: expected one target and one frame or range before named arguments".into());
        }
        let time_count = [
            a.pos.len() == 2,
            a.kw.contains_key("frame"),
            a.kw.contains_key("frames"),
        ]
        .into_iter()
        .filter(|b| *b)
        .count();
        if time_count != 1 {
            return Err("anim: specify exactly one frame or range (start..end, frame= or frames=)".into());
        }
        let target = a.str_or(0, "target", "")?;
        let rest = self
            .scene
            .objects
            .get(&target)
            .ok_or_else(|| format!("anim: unknown object '{target}'"))?
            .transform;
        let (f0, f1) = a.frames(1).unwrap().as_range("anim")?;
        if a.kw.contains_key("interpolation") && a.kw.contains_key("ease") {
            return Err("anim: choose either interpolation or ease".into());
        }
        let ease = Easing::from_name(&a.str_or(99, "interpolation", &a.str_or(99, "ease", "cubic_in_out")?)?);
        let channels = [
            (
                AnimChannel::Translation,
                a.track_start("from_pos"),
                a.leg(rest.translation, "from_pos", "move", "to_pos")?,
            ),
            (
                AnimChannel::RotationDeg,
                a.track_start("from_rot"),
                a.leg(rest.rotation_deg, "from_rot", "rot", "to_rot")?,
            ),
            (
                AnimChannel::Scale,
                a.track_start("from_scale"),
                a.leg(rest.scale, "from_scale", "scale", "to_scale")?,
            ),
        ];
        if channels.iter().all(|(_, _, leg)| leg.is_none()) {
            return Err("anim: expected move, rot, scale, to_pos, to_rot or to_scale".into());
        }
        self.extend_timeline(f1);
        for (channel, boundary, leg) in channels {
            if let Some((start, end)) = leg {
                self.push_track(&target, channel, f0, start, f1, end, ease, boundary);
            }
        }
        Ok(Value::Unit)
    }

    /// Drive optics independently of camera motion. Validate all three
    /// channels before modifying the timeline or replacing existing keys.
    pub(super) fn animate_camera(&mut self, a: &EvalArgs, argc: usize) -> Result<Value, String> {
        if argc != a.pos.len() + a.kw.len() {
            return Err("anim_cam: duplicate named argument".into());
        }
        if let Some(key) =
            a.kw.keys()
                .filter(|k| {
                    !matches!(
                        k.as_str(),
                        "cam" | "frame" | "frames" | "lens" | "focus" | "fstop" | "ease" | "interpolation"
                    )
                })
                .min()
        {
            return Err(format!("anim_cam: unknown argument '{key}'. Use lens, focus or fstop"));
        }
        if a.pos.len() > 2 || (!a.pos.is_empty() && a.kw.contains_key("cam")) {
            return Err("anim_cam: expected one camera and one frame or range".into());
        }
        let times = [
            a.pos.len() == 2,
            a.kw.contains_key("frame"),
            a.kw.contains_key("frames"),
        ];
        if times.into_iter().filter(|b| *b).count() != 1 {
            return Err("anim_cam: specify one frame or range (start..end, frame= or frames=)".into());
        }
        let active = self
            .scene
            .cameras
            .first()
            .ok_or("anim_cam: create a camera with cam() first")?;
        let id = a.str_or(0, "cam", &active.id)?;
        let camera = self
            .scene
            .cameras
            .iter()
            .find(|c| c.id == id)
            .ok_or_else(|| format!("anim_cam: unknown camera '{id}'"))?;
        let (f0, f1) = a.frames(1).unwrap().as_range("anim_cam")?;
        if a.kw.contains_key("interpolation") && a.kw.contains_key("ease") {
            return Err("anim_cam: choose either interpolation or ease".into());
        }
        let name = a.str_or(99, "interpolation", &a.str_or(99, "ease", "cubic_in_out")?)?;
        let easing = Easing::try_from_name(&name)
            .filter(|e| !matches!(e, Easing::Slerp | Easing::Spring { .. } | Easing::CatmullRom))
            .ok_or_else(|| {
                format!("anim_cam: '{name}' is not a bounded scalar easing. Try linear, smooth, cubic_in_out or step")
            })?;
        let mut legs = Vec::with_capacity(3);
        for (key, channel) in [
            ("lens", AnimChannel::CameraLens),
            ("focus", AnimChannel::CameraFocus),
            ("fstop", AnimChannel::CameraFstop),
        ] {
            let Some(arg) = a.kw.get(key) else { continue };
            let [start, end] = match arg {
                Value::Number(n) => [*n; 2],
                Value::Tuple(v) | Value::List(v) if v.len() == 2 && f0 < f1 => arg.as_vec2(key)?,
                _ => {
                    return Err(format!(
                        "anim_cam: {key} expects a number or a (start,end) pair across a frame range"
                    ))
                }
            };
            for v in [start, end] {
                if !(v > 0. && (v as f32).is_normal()) {
                    return Err(format!("anim_cam: {key} needs finite positive endpoints"));
                }
                if key == "fstop" && v < 0.1 {
                    return Err("anim_cam: fstop must be at least 0.1".into());
                }
            }
            legs.push((channel, start, end));
        }
        if legs.is_empty() {
            return Err("anim_cam: expected lens, focus or fstop".into());
        }
        if a.kw.contains_key("focus")
            && !a.kw.contains_key("fstop")
            && !camera.dof_fstop.is_some_and(|n| n > 0.)
            && !self
                .scene
                .animations
                .iter()
                .any(|t| t.target_id == id && t.channel == AnimChannel::CameraFstop && !t.keyframes.is_empty())
        {
            return Err("anim_cam: set fstop here or dof_fstop on cam() to enable focus blur".into());
        }
        self.extend_timeline(f1);
        for (channel, start, end) in legs {
            self.push_track(&id, channel, f0, [start; 3], f1, [end; 3], easing, Start::Explicit);
        }
        Ok(Value::Unit)
    }

    pub(super) fn ik_channel(&mut self, id: &str, tip: &str) -> Option<&mut u32> {
        let channel = AnimChannel::IkTarget {
            tip_bone: tip.to_owned(),
            chain: 0,
        };
        let i = self.resources.tracks.lookup(&self.scene.animations, id, &channel)?;
        match &mut self.scene.animations[i].channel {
            AnimChannel::IkTarget { chain, .. } => Some(chain),
            _ => None,
        }
    }

    pub(super) fn extend_timeline(&mut self, end: f64) {
        // The playback range has integer endpoints. Keep the actual subframe on
        // the key, and include the first whole frame that can show its final pose.
        self.scene.timeline.end_frame = self.scene.timeline.end_frame.max(end.ceil() as u32);
    }

    pub(super) fn push_track(
        &mut self,
        id: &str,
        channel: AnimChannel,
        f0: f64,
        from: [f64; 3],
        f1: f64,
        to: [f64; 3],
        easing: Easing,
        boundary: Start,
    ) {
        let mut keys = Vec::with_capacity(2);
        if f0 != f1 {
            keys.push(Keyframe {
                frame: f0,
                value: from,
                easing,
            });
        }
        keys.push(Keyframe {
            frame: f1,
            value: to,
            easing: if f0 == f1 { easing } else { Easing::Linear },
        });
        self.put_keys(id, channel, keys, boundary);
    }

    pub(super) fn put_keys(&mut self, id: &str, channel: AnimChannel, mut keys: Vec<Keyframe>, boundary: Start) {
        // A generated path with zero duration can contain many coincident
        // samples. The last requested value wins, as it does on export.
        keys.dedup_by(|next, earlier| {
            if next.frame == earlier.frame {
                std::mem::swap(next, earlier);
                true
            } else {
                false
            }
        });
        let Some(first) = keys.first() else { return };
        let start = first.frame;
        let end = keys.last().unwrap().frame;
        let tracks = &mut self.scene.animations;
        let index = &mut self.resources.tracks;
        let Some(i) = index.lookup(tracks, id, &channel) else {
            if let Some(map) = &mut index.0 {
                map.insert(Index::key(id, &channel), tracks.len());
            }
            tracks.push(AnimTrack {
                target_id: id.to_owned(),
                channel,
                keyframes: keys,
            });
            return;
        };

        let old = &mut tracks[i].keyframes;
        if let Some(last) = old.last_mut() {
            if last.frame < start {
                old.extend(keys);
                return;
            }
            if last.frame == start && start < end {
                if boundary == Start::Explicit {
                    last.value = keys[0].value;
                }
                last.easing = keys[0].easing;
                old.extend(keys.into_iter().skip(1));
                return;
            }
        }
        // Re-authoring a span drops obsolete interior samples but keeps
        // unrelated earlier and later legs, including the outgoing easing.
        let lo = old.partition_point(|k| k.frame < start);
        let hi = old.partition_point(|k| k.frame <= end);
        // Replaying an appended interval must not reset its shared start
        // to the rest pose. Single keys are always explicit corrections.
        if boundary == Start::Continue && start < end && lo < hi && old[lo].frame == start {
            keys[0].value = old[lo].value;
        }
        if hi < old.len() && hi > lo && old[hi - 1].frame == end {
            keys.last_mut().unwrap().easing = old[hi - 1].easing;
        }
        old.splice(lo..hi, keys);
    }
}
