//! Check a native GLB against the scene prepared for export. The geometry importer
//! evaluates only the default pose. A missing animation can have exactly that pose.
use super::{arr, idx, Doc, ImportedAsset};
use crate::glb::{animation, camera, scale_z_to_y, z_to_y};
use neoblender_ir::{AnimChannel, Easing, Scene};
use serde::Serialize;
use serde_json::Value;
use std::collections::{btree_map::Entry, BTreeMap};
use std::path::Path;

#[cfg(test)]
mod camera_tests;

#[derive(Default, Debug, Clone, Serialize)]
pub struct MotionCheck {
    pub expected_channels: usize,
    pub file_channels: usize,
    pub checked_keys: usize,
    pub end_seconds: f64,
    #[serde(skip)]
    pub issues: Vec<String>,
}

/// Read mesh data and inspect actual binary keyframes in a single parse. This
/// checks NeoBlender's own sampler conventions, not arbitrary third-party glTF.
pub fn read_back_glb(path: &Path, scene: &Scene) -> Result<(ImportedAsset, MotionCheck), String> {
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    let (mut doc, motion) = checked_doc(&bytes, path.parent(), scene)?;
    let prims = doc.primitives()?;
    Ok((doc.build_asset(prims)?, motion))
}

pub(super) fn checked_doc<'a>(
    bytes: &'a [u8],
    dir: Option<&Path>,
    scene: &Scene,
) -> Result<(Doc<'a>, MotionCheck), String> {
    let mut doc = Doc::parse(bytes, dir)?;
    doc.check_extensions()?;
    let motion = verify(&doc, scene);
    Ok((doc, motion))
}

// Key by root too for bone names reused by several armatures. For cameras and
// regular objects the node's own name is the source id.
#[derive(Ord, PartialOrd, Eq, PartialEq, Debug, Clone, Copy)]
enum Target<'a> {
    Joint(&'a str, &'a str),
    Object(&'a str),
    Camera(&'a str),
}

impl<'s> Target<'s> {
    fn name(self) -> &'s str {
        match self {
            Self::Joint(_, id) | Self::Object(id) | Self::Camera(id) => id,
        }
    }
}

#[derive(Default)]
struct Keys {
    // All authored keys (including every frame of baked IK). The file may
    // contain additional samples for easing or large rotation steps.
    values: Vec<(f32, [f64; 4])>,
    step: bool,
}

impl Keys {
    fn push(&mut self, t: f32, value: [f64; 4]) {
        if self.values.last().is_some_and(|k| k.0 == t) {
            self.values.pop();
        }
        self.values.push((t, value));
    }

    fn verify(&self, path: &str, times: &[f64], output: &[f64], width: usize) -> Result<usize, String> {
        let rotation = path == "rotation";
        if width != if rotation { 4 } else { 3 } || output.len() != width * times.len() || times.is_empty() {
            return Err("invalid sampler dimensions".into());
        }
        if times.iter().any(|t| !t.is_finite() || *t < 0.)
            || times.windows(2).any(|t| t[1] <= t[0])
            || output.iter().any(|x| !x.is_finite())
        {
            return Err("non-finite values or invalid sampling times".into());
        }
        if times[0] != self.values[0].0 as f64 || times.last().copied() != self.values.last().map(|k| k.0 as f64) {
            return Err("time span differs from the scene".into());
        }
        let mut index = 0;
        for &(t, value) in &self.values {
            while index < times.len() && times[index] < t as f64 {
                index += 1;
            }
            if times.get(index) != Some(&(t as f64)) {
                return Err(format!("missing key at {t:.6}s"));
            }
            let actual = &output[index * width..(index + 1) * width];
            // q and -q encode the same rotation.
            let matches = |sign: f64| {
                actual
                    .iter()
                    .zip(value)
                    .all(|(a, b)| (a - sign * b).abs() <= 2e-6 * b.abs().max(1.))
            };
            if !(matches(1.) || rotation && matches(-1.)) {
                return Err(format!("wrong value at {t:.6}s"));
            }
        }
        Ok(self.values.len())
    }
}

fn verify(doc: &Doc<'_>, scene: &Scene) -> MotionCheck {
    let mut check = Verifier::default();
    let clips = arr(&doc.json, "animations");
    if clips.is_empty() && scene.animations.is_empty() && scene.cameras.iter().all(|c| c.up_keys.len() < 2) {
        return check.report;
    }
    if scene.timeline.fps <= 0. || !scene.timeline.fps.is_finite() {
        check.report.issues.push("invalid frame rate".into());
        return check.report;
    }
    check.index(doc, scene, clips);
    let unit = scene.units.to_meters_scale();
    let position = |v| {
        let [x, y, z] = z_to_y(v);
        [x * unit, y * unit, z * unit, 0.]
    };
    let timeline = &scene.timeline;
    let joints = animation::Joints::new(scene);
    let first = f64::from(timeline.start_frame);
    let fps = timeline.fps;
    let mut expected = BTreeMap::new();
    let needed: std::collections::HashSet<_> = scene.visible_hierarchy().into_iter().map(|(id, _, _)| id).collect();
    for tr in scene.animations.iter().filter(|t| !t.keyframes.is_empty()) {
        let id = tr.target_id.as_str();
        let (target, path) = match &tr.channel {
            AnimChannel::BoneRotDeg { bone } => (Target::Joint(id, bone), "rotation"),
            AnimChannel::CameraPos
            | AnimChannel::CameraTarget
            | AnimChannel::CameraLens
            | AnimChannel::CameraFocus
            | AnimChannel::CameraFstop
            | AnimChannel::IkTarget { .. } => continue,
            _ if !needed.contains(id) => continue,
            AnimChannel::Translation => (Target::Object(id), "translation"),
            AnimChannel::Scale => (Target::Object(id), "scale"),
            AnimChannel::RotationDeg => (Target::Object(id), "rotation"),
        };
        // As in evaluation, only the last nonempty track wins.
        expected.insert((target, path), tr);
    }
    for ((target, path), tr) in expected {
        // Independently expect the poses at the two cuts, and every
        // authored key between them, on a clock starting at zero.
        let track = animation::ordered(tr);
        let src = &track.keyframes;
        let last = if timeline.start_frame == 0 && timeline.end_frame == 0 {
            src.last().unwrap().frame.max(0.)
        } else {
            f64::from(timeline.end_frame).max(first)
        };
        let mut keys = Keys {
            step: src.len() > 1 && src[..src.len() - 1].iter().all(|k| matches!(k.easing, Easing::Step)),
            ..Keys::default()
        };
        let rotation = joints.for_track(tr);
        let mut record = |frame: f64, v: [f64; 3]| {
            let value = match path {
                "translation" => position(v),
                "scale" => {
                    let [x, y, z] = scale_z_to_y(v);
                    [x, y, z, 0.]
                }
                _ => rotation.gltf(v),
            };
            keys.push(((frame - first) / fps) as f32, value);
        };
        record(first, track.sample(first).unwrap());
        for k in src.iter().filter(|k| k.frame > first && k.frame < last) {
            record(k.frame, k.value);
        }
        record(last, track.sample(last).unwrap());

        check.channel(doc, target, path, keys);
    }
    let has_zoom = match verify_cameras(doc, scene, &mut check) {
        Ok(used) => used,
        Err(issue) => {
            check.report.issues.push(issue);
            return check.report;
        }
    };
    let declarations = |field| {
        arr(&doc.json, field)
            .iter()
            .filter(|e| e.as_str() == Some(camera::POINTER))
            .count()
    };
    if declarations("extensionsUsed") != usize::from(has_zoom) || declarations("extensionsRequired") != 0 {
        check
            .report
            .issues
            .push("incorrect KHR_animation_pointer declaration".into());
    }

    for pointer in check.zooms.keys() {
        check
            .report
            .issues
            .push(format!("camera zoom: unexpected or duplicate pointer {pointer}"));
    }
    for &(target, path) in check.channels.keys() {
        check
            .report
            .issues
            .push(format!("unexpected or duplicate {}.{path}", target.name()));
    }
    check.report
}

/// Index references to file channels, not every sampled pose in the scene.
/// This also accepts reordered samplers and channels. The largest temporary
/// arrays are one camera's translation/rotation pair and one decoded sampler.
#[derive(Default)]
struct Verifier<'a> {
    channels: BTreeMap<(Target<'a>, &'a str), Channel<'a>>,
    zooms: BTreeMap<&'a str, (&'a Value, &'a Value)>,
    cached_time: Option<(usize, Vec<f64>)>,
    report: MotionCheck,
}

struct Channel<'a> {
    clip: &'a Value,
    channel: &'a Value,
    joint: Option<&'a Value>,
}

impl<'a> Verifier<'a> {
    fn index(&mut self, doc: &'a Doc<'_>, scene: &Scene, clips: &'a [Value]) {
        let nodes = arr(&doc.json, "nodes");
        // Only joints need root lookup, to distinguish identical bone names.
        // Walk once from each exported skeleton root, even on long chains.
        let mut joint_roots = vec![None; nodes.len()];
        if !scene.rigs.is_empty() {
            let mut stack = Vec::new();
            for (root, n) in nodes.iter().enumerate() {
                let Some(rig) = n["name"].as_str().and_then(|id| scene.rigs.get(id)) else {
                    continue;
                };
                if n.get("mesh").is_some() || n.get("camera").is_some() {
                    continue;
                }
                let names: std::collections::HashSet<_> = rig.bones.iter().map(|b| b.name.as_str()).collect();
                stack.push(root);
                while let Some(i) = stack.pop() {
                    for child in arr(&nodes[i], "children")
                        .iter()
                        .filter_map(|v| usize::try_from(v.as_u64()?).ok())
                    {
                        if child < nodes.len()
                            && joint_roots[child].is_none()
                            && nodes[child].get("mesh").is_none()
                            && nodes[child]["name"].as_str().is_some_and(|s| names.contains(s))
                        {
                            joint_roots[child] = Some(root);
                            stack.push(child);
                        }
                    }
                }
            }
        }
        let name = |i: usize| nodes[i]["name"].as_str().unwrap_or("");
        for clip in clips {
            for c in arr(clip, "channels") {
                self.report.file_channels += 1;
                let t = &c["target"];
                if t["path"] == "pointer" {
                    if t.get("node").is_some() {
                        self.report
                            .issues
                            .push("camera zoom: a pointer target must omit node".into());
                    } else if let Some(pointer) = t["extensions"][camera::POINTER]["pointer"].as_str() {
                        if let Entry::Vacant(slot) = self.zooms.entry(pointer) {
                            slot.insert((clip, c));
                        } else {
                            self.report
                                .issues
                                .push(format!("camera zoom: unexpected or duplicate pointer {pointer}"));
                        }
                    } else {
                        self.report.issues.push("camera zoom: missing pointer".into());
                    }
                    continue;
                }
                let Some(node) = idx(t, "node").filter(|&n| n < nodes.len()) else {
                    self.report.issues.push("invalid animation target node".into());
                    continue;
                };
                let path = t["path"].as_str().unwrap_or("");
                let id = name(node);
                let target = if nodes[node].get("camera").is_some() {
                    Target::Camera(id)
                } else if let Some(root) = joint_roots[node] {
                    Target::Joint(name(root), id)
                } else {
                    Target::Object(id)
                };

                if let Entry::Vacant(slot) = self.channels.entry((target, path)) {
                    slot.insert(Channel {
                        clip,
                        channel: c,
                        joint: joint_roots[node].map(|_| &nodes[node]),
                    });
                } else {
                    self.report.issues.push(format!("unexpected or duplicate {id}.{path}"));
                }
            }
        }
    }

    fn channel(&mut self, doc: &Doc<'_>, target: Target<'a>, path: &'a str, keys: Keys) {
        self.report.expected_channels += 1;
        let Some(Channel { clip, channel, joint }) = self.channels.remove(&(target, path)) else {
            self.report.issues.push(format!("missing {target:?}.{path}"));
            return;
        };
        let id = target.name();
        let mut check = || {
            let s = idx(channel, "sampler")
                .and_then(|i| arr(clip, "samplers").get(i))
                .ok_or("invalid sampler")?;
            let input = idx(s, "input").ok_or("missing sampler input")?;
            if self.cached_time.as_ref().map(|(i, _)| *i) != Some(input) {
                let (times, d) = doc.accessor(input)?;
                if d != 1 {
                    return Err("invalid time accessor".to_string());
                }
                self.cached_time = Some((input, times));
            }
            let times = &self.cached_time.as_ref().unwrap().1;
            let (output, width) = doc.accessor(idx(s, "output").ok_or("missing sampler output")?)?;
            let count = keys.verify(path, times, &output, width)?;
            if let Some(node) = joint.filter(|_| path == "rotation") {
                // Check the paused pose even if the joint drives no
                // visible mesh or rotates a perfectly symmetric part.
                let mut default = [0., 0., 0., 1.];
                if let Some(rotation) = node.get("rotation") {
                    let q = rotation
                        .as_array()
                        .filter(|q| q.len() == 4)
                        .ok_or("invalid joint rotation")?;
                    for (dst, value) in default.iter_mut().zip(q) {
                        *dst = value.as_f64().ok_or("invalid joint rotation")?;
                    }
                }
                let matches = |sign: f64| {
                    default
                        .iter()
                        .zip(&output[..4])
                        .all(|(a, b)| (a - sign * b).abs() <= 2e-6)
                };
                if !matches(1.) && !matches(-1.) {
                    return Err("default joint rotation differs from the first key".into());
                }
            }
            let mode = s["interpolation"].as_str().unwrap_or("LINEAR");
            if mode != if keys.step { "STEP" } else { "LINEAR" } {
                return Err("interpolation differs from the scene".to_string());
            }
            Ok((count, times[times.len() - 1]))
        };
        match check() {
            Ok((count, end)) => {
                self.report.checked_keys += count;
                self.report.end_seconds = self.report.end_seconds.max(end);
            }
            Err(e) => self.report.issues.push(format!("{id}.{path}: {e}")),
        }
    }
}

/// Camera transforms target nodes. Field of view instead targets a
/// perspective definition and can be animated without any node tracks.
fn verify_cameras<'s>(doc: &Doc<'_>, scene: &'s Scene, check: &mut Verifier<'s>) -> Result<bool, String> {
    let mut has_zoom = false;
    let timeline = &scene.timeline;
    if scene.cameras.is_empty() || !timeline.is_animated() {
        return Ok(has_zoom);
    }
    let plan = animation::Plan::new(scene)?;
    let mut frames = neoblender_kernel::FrameSampler::new(scene);
    let scale = scene.units.to_meters_scale();
    for (index, cam) in scene.cameras.iter().enumerate() {
        let shot = camera::Shot::new(scene, cam, &plan)?;
        if shot.moving {
            let times = shot.pose_times(&plan, timeline)?;
            let keys = || Keys {
                values: Vec::with_capacity(times.len()),
                step: false,
            };
            let (mut pos, mut rot) = (keys(), keys());
            for (time, frame) in times {
                let (p, q) = shot.pose(scene, &mut frames, frame);
                let [x, y, z] = z_to_y(p);
                pos.push(time, [x * scale, y * scale, z * scale, 0.]);
                rot.push(time, q);
            }
            check.channel(doc, Target::Camera(&cam.id), "translation", pos);
            check.channel(doc, Target::Camera(&cam.id), "rotation", rot);
        }
        let definition = &doc.json["cameras"][index];
        let projection = &definition["perspective"];
        let aspect = match projection.get("aspectRatio") {
            Some(v) => v.as_f64().filter(|a| *a > 0.).ok_or("invalid camera aspect ratio")?,
            None => camera::DEFAULT_ASPECT,
        };
        if let Some(zoom) = shot.zoom(&plan, timeline, aspect)? {
            if definition["name"] != cam.id
                || definition["type"] != "perspective"
                || projection["yfov"].as_f64().map(|v| v as f32) != Some(zoom.points[0].1)
            {
                return Err(format!(
                    "camera '{}' projection differs from the first zoom key",
                    cam.id
                ));
            }
            has_zoom = true;
            check.report.expected_channels += 1;
            let pointer = format!("/cameras/{index}/perspective/yfov");
            let Some((clip, channel)) = check.zooms.remove(pointer.as_str()) else {
                check.report.issues.push(format!("missing camera zoom {pointer}"));
                continue;
            };
            match verify_zoom(doc, clip, channel, &pointer, zoom) {
                Ok((count, end)) => {
                    check.report.checked_keys += count;
                    check.report.end_seconds = check.report.end_seconds.max(end);
                }
                Err(issue) => check.report.issues.push(format!("camera zoom: {issue}")),
            }
        }
    }
    Ok(has_zoom)
}

fn verify_zoom(
    doc: &Doc<'_>,
    clip: &Value,
    channel: &Value,
    pointer: &str,
    zoom: camera::Zoom,
) -> Result<(usize, f64), String> {
    let sampler = idx(channel, "sampler")
        .and_then(|i| arr(clip, "samplers").get(i))
        .ok_or("invalid sampler")?;
    let mode = sampler["interpolation"].as_str().unwrap_or("LINEAR");
    if mode != if zoom.step { "STEP" } else { "LINEAR" } {
        return Err("interpolation differs from the scene".into());
    }
    for (field, time) in [("input", true), ("output", false)] {
        let i = idx(sampler, field).ok_or_else(|| format!("missing sampler {field}"))?;
        let acc = &doc.json["accessors"][i];
        if acc["componentType"] != 5126 || acc["type"] != "SCALAR" || idx(acc, "count") != Some(zoom.points.len()) {
            return Err(format!("invalid {field} accessor"));
        }
        let (values, _) = doc.accessor(i)?;
        for (&value, &(t, fov)) in values.iter().zip(&zoom.points) {
            if value != f64::from(if time { t } else { fov }) {
                return Err(format!("wrong {field} at {t:.6}s for {pointer}"));
            }
        }
        if time
            && (acc["min"][0].as_f64() != Some(0.)
                || acc["max"][0].as_f64().map(|v| v as f32) != Some(zoom.points.last().unwrap().0))
        {
            return Err("time bounds differ from the scene".into());
        }
    }
    Ok((zoom.points.len(), f64::from(zoom.points.last().unwrap().0)))
}
