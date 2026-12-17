//! Check a native GLB against the scene prepared for export. The geometry importer
//! evaluates only the default pose. A missing animation can have exactly that pose.
use super::{arr, idx, Doc, ImportedAsset};
use crate::glb::{quat_z_to_y, scale_z_to_y, view_pose, z_to_y};
use neoblender_ir::{AnimChannel, Quat, Scene};
use serde::Serialize;
use std::{collections::BTreeMap, path::Path};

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
    let mut doc = Doc::parse(&bytes, path.parent())?;
    doc.check_extensions()?;
    let motion = verify(&doc, scene);
    let prims = doc.primitives()?;
    Ok((doc.build_asset(prims)?, motion))
}

// Key by root too for bone names reused by several armatures. For cameras and
// regular objects the node's own name is the source id.
#[derive(Ord, PartialOrd, Eq, PartialEq, Debug)]
enum Target<'a> {
    Joint(&'a str, &'a str),
    Object(&'a str),
    Camera(&'a str),
}

#[derive(Default)]
struct Keys {
    // All authored keys (including every frame of baked IK). The file may
    // contain additional samples for easing or large rotation steps.
    values: Vec<(f32, [f64; 4])>,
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
    let mut report = MotionCheck::default();
    let clips = arr(&doc.json, "animations");
    if clips.is_empty() && scene.animations.is_empty() {
        return report;
    }
    let mut expected = BTreeMap::<(Target, &str), Keys>::new();
    let unit = scene.units.to_meters_scale();
    let position = |v| {
        let [x, y, z] = z_to_y(v);
        [x * unit, y * unit, z * unit, 0.]
    };
    let timeline = &scene.timeline;
    let fps = if timeline.fps > 0. { timeline.fps } else { 30. };
    let needed = crate::glb::needed_objects(scene);
    for tr in scene.animations.iter().filter(|t| !t.keyframes.is_empty()) {
        let id = tr.target_id.as_str();
        let (target, path) = match &tr.channel {
            AnimChannel::BoneRotDeg { bone } => (Target::Joint(id, bone), "rotation"),
            AnimChannel::CameraPos | AnimChannel::CameraTarget | AnimChannel::IkTarget { .. } => continue,
            _ if !needed.contains(id) => continue,
            AnimChannel::Translation => (Target::Object(id), "translation"),
            AnimChannel::Scale => (Target::Object(id), "scale"),
            AnimChannel::RotationDeg => (Target::Object(id), "rotation"),
        };
        let keys = expected.entry((target, path)).or_default();
        let mut sorted = tr.keyframes.iter().collect::<Vec<_>>();
        sorted.sort_by(|a, b| a.frame.total_cmp(&b.frame));
        for k in sorted {
            let value = match path {
                "translation" => position(k.value),
                "scale" => {
                    let [x, y, z] = scale_z_to_y(k.value);
                    [x, y, z, 0.]
                }
                _ => quat_z_to_y(Quat::from_euler_xyz_deg(k.value)),
            };
            keys.push((k.frame.max(0.) / fps) as f32, value);
        }
    }
    if timeline.is_animated() {
        for cam in &scene.cameras {
            let tracks = scene
                .animations
                .iter()
                .filter(|t| {
                    t.target_id == cam.id && matches!(t.channel, AnimChannel::CameraPos | AnimChannel::CameraTarget)
                })
                .collect::<Vec<_>>();
            if tracks.is_empty() {
                continue;
            }
            let (mut pos, mut rot) = (Keys::default(), Keys::default());
            for f in timeline.start_frame..=timeline.end_frame {
                let mut p = cam.position;
                let mut target = cam.target;
                for tr in &tracks {
                    if let Some(v) = tr.sample(f as f64) {
                        if matches!(tr.channel, AnimChannel::CameraPos) {
                            p = v;
                        } else {
                            target = v;
                        }
                    }
                }
                let time = (f - timeline.start_frame) as f32 / timeline.fps.max(1.) as f32;
                pos.push(time, position(p));
                rot.push(time, view_pose(p, target, cam.up));
            }
            expected.insert((Target::Camera(&cam.id), "translation"), pos);
            expected.insert((Target::Camera(&cam.id), "rotation"), rot);
        }
    }
    report.expected_channels = expected.len();
    let nodes = arr(&doc.json, "nodes");
    let mut parent = vec![None; nodes.len()];
    for (i, n) in nodes.iter().enumerate() {
        for c in arr(n, "children") {
            if let Some(slot) = c.as_u64().and_then(|v| parent.get_mut(v as usize)) {
                *slot = Some(i)
            }
        }
    }
    let name = |i: usize| nodes[i]["name"].as_str().unwrap_or("");
    for clip in clips {
        for c in arr(clip, "channels") {
            report.file_channels += 1;
            let t = &c["target"];
            let Some(node) = idx(t, "node").filter(|&n| n < nodes.len()) else {
                report.issues.push("invalid animation target node".into());
                continue;
            };
            let mut root = node;
            for _ in 0..nodes.len() {
                let Some(p) = parent[root] else { break };
                root = p;
            }
            let path = t["path"].as_str().unwrap_or("");
            let id = name(node);
            let target = if nodes[node].get("camera").is_some() {
                Target::Camera(id)
            } else if nodes[node].get("mesh").is_none()
                && scene
                    .rigs
                    .get(name(root))
                    .is_some_and(|rig| rig.bones.iter().any(|b| b.name == id))
            {
                Target::Joint(name(root), id)
            } else {
                Target::Object(id)
            };
            let Some(keys) = expected.remove(&(target, path)) else {
                report.issues.push(format!("unexpected or duplicate {id}.{path}"));
                continue;
            };
            let check = || {
                let s = idx(c, "sampler")
                    .and_then(|i| arr(clip, "samplers").get(i))
                    .ok_or("invalid sampler")?;
                let (times, d) = doc.accessor(idx(s, "input").ok_or("missing sampler input")?)?;
                if d != 1 {
                    return Err("invalid time accessor".to_string());
                }
                let (output, width) = doc.accessor(idx(s, "output").ok_or("missing sampler output")?)?;
                let count = keys.verify(path, &times, &output, width)?;
                Ok((count, times[times.len() - 1]))
            };
            match check() {
                Ok((count, end)) => {
                    report.checked_keys += count;
                    report.end_seconds = report.end_seconds.max(end);
                }
                Err(e) => report.issues.push(format!("{id}.{path}: {e}")),
            }
        }
    }
    for (target, path) in expected.keys() {
        report.issues.push(format!("missing {target:?}.{path}"));
    }
    report
}
