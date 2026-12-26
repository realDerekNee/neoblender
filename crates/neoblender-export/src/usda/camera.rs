//! A USD camera looks down its local -Z and uses +Y as up even on a Z-up
//! stage. Resolve the look-at rotation and optical settings on one clock.
use super::sanitize_usd_ident;
use crate::glb::animation::ordered;
use neoblender_ir::{AnimChannel, AnimTrack, Camera, CameraOptics, Easing, Keyframe, Quat, Scene, Vec3};
use neoblender_kernel::{camera_at, FrameSampler};
use std::{borrow::Cow, collections::HashSet, fmt::Write};

const MAX_SAMPLES: usize = 1 << 20;
const INDENT: &str = "            ";

struct Tracks<'s> {
    position: Option<Cow<'s, AnimTrack>>,
    target: Option<Cow<'s, AnimTrack>>,
    optics: [Option<Cow<'s, AnimTrack>>; 3],
}

impl<'s> Tracks<'s> {
    fn new(scene: &'s Scene, cam: &Camera, active: bool) -> Result<Self, String> {
        let mut tracks = Self {
            position: None,
            target: None,
            optics: Default::default(),
        };
        for tr in &scene.animations {
            if tr.keyframes.is_empty() {
                continue;
            }
            let named = tr.target_id == cam.id;
            let motion = named || (active && tr.target_id == "main");
            let slot = match tr.channel {
                AnimChannel::CameraPos if motion => &mut tracks.position,
                AnimChannel::CameraTarget if motion => &mut tracks.target,
                AnimChannel::CameraLens if named => &mut tracks.optics[0],
                AnimChannel::CameraFocus if named => &mut tracks.optics[1],
                AnimChannel::CameraFstop if named => &mut tracks.optics[2],
                _ => continue,
            };
            if tr
                .keyframes
                .iter()
                .any(|k| !k.frame.is_finite() || !k.value.iter().all(|x| x.is_finite()))
            {
                return Err(format!("USD camera '{}' has a non-finite key", cam.id));
            }
            *slot = Some(ordered(tr));
        }
        Ok(tracks)
    }

    fn auto(&self, cam: &Camera) -> bool {
        self.position.is_none() && cam.auto_frame.is_some()
    }

    fn times(&self, scene: &Scene, cam: &Camera, start: f64, end: f64) -> Result<Vec<f64>, String> {
        let mut times = vec![start];
        let mut dense = false;
        let mut keyed = false;
        let auto = self.auto(cam);
        let mut keys = |items: &[Keyframe], pose: bool| {
            if items.is_empty() {
                return;
            }
            keyed = true;
            for (i, key) in items.iter().enumerate() {
                let f = key.frame;
                if f > start && f < end {
                    times.push(f);
                }
                if i == 0 {
                    continue;
                }
                let prev = &items[i - 1];
                if prev.frame >= end || f <= start {
                    continue;
                }
                if matches!(prev.easing, Easing::Step) {
                    // USD linearly interpolates samples. Keep a hold right
                    // up to the cut, even when the cut is fractional.
                    let before = f - (1e-4_f64).min((f - prev.frame) * 0.001);
                    if before > start && before < end && before < f {
                        times.push(before);
                    }
                } else if pose || !matches!(prev.easing, Easing::Linear) {
                    dense = true;
                }
            }
        };
        for tr in self.optics.iter().flatten() {
            keys(&tr.keyframes, false);
        }
        for tr in [&self.position, &self.target].into_iter().flatten() {
            keys(&tr.keyframes, true);
        }
        keys(&cam.up_keys, true);
        if auto {
            for tr in &scene.animations {
                if !tr.channel.is_camera() {
                    keys(&tr.keyframes, true);
                }
            }
        }
        if keyed && end > start {
            times.push(end);
        }
        if dense && end > start {
            let lo = start.ceil();
            let n = (end.floor() - lo + 1.).max(0.);
            if n > MAX_SAMPLES as f64 {
                return Err(format!(
                    "USD camera animation exceeds {MAX_SAMPLES} samples. Shorten the timeline"
                ));
            }
            times.extend((0..n as usize).map(|i| lo + i as f64));
        }
        times.sort_unstable_by(f64::total_cmp);
        times.dedup();
        if times.len() > MAX_SAMPLES {
            return Err(format!("Too many samples on USD camera '{}'", cam.id));
        }
        Ok(times)
    }
}

#[derive(Clone, Copy)]
struct Sample {
    time: f64,
    eye: [f64; 3],
    orient: [f64; 4],
    focal: f64,
    fstop: f64,
    focus: f64,
}

fn orientation(eye: Vec3, target: Vec3, up: Vec3) -> [f64; 4] {
    let z = (eye - target).normalized();
    let up = if up.length_sq() > 1e-8 {
        up.normalized()
    } else {
        Vec3::Z
    };
    let y = if z.dot(up).abs() > 0.999 {
        if z.y.abs() < 0.9 {
            Vec3::Y
        } else {
            Vec3::X
        }
    } else {
        up
    };
    let x = y.cross(z).normalized();
    let q = Quat::from_basis(x, z.cross(x).normalized(), z);
    [q.w, q.x, q.y, q.z]
}

fn attribute<T: PartialEq>(
    out: &mut String,
    name: &str,
    samples: &[Sample],
    get: impl Fn(&Sample) -> T,
    value: impl Fn(T) -> String,
) {
    let first = get(&samples[0]);
    let _ = writeln!(out, "{INDENT}{name} = {}", value(get(&samples[0])));
    if samples[1..].iter().all(|v| get(v) == first) {
        return;
    }
    let _ = writeln!(out, "{INDENT}{name}.timeSamples = {{");
    for (i, s) in samples.iter().enumerate() {
        let comma = if i + 1 < samples.len() { "," } else { "" };
        let _ = writeln!(out, "{INDENT}    {}: {}{}", s.time, value(get(s)), comma);
    }
    let _ = writeln!(out, "{INDENT}}}");
}

pub(super) fn write(out: &mut String, scene: &Scene, start: f64, end: f64, aspect: f64) -> Result<(), String> {
    if scene.cameras.is_empty() {
        return Ok(());
    }
    if !(aspect.is_finite() && aspect > 0.) {
        return Err("USD camera aspect must be finite and positive".into());
    }
    let mut names = HashSet::new();
    let mut eval = FrameSampler::new(scene);
    // USD focal lengths and film apertures are tenths of a stage
    // unit. Focus and translation use whole stage units.
    let unit = scene.units.to_meters_scale();
    let film = 0.01 / unit;
    out.push_str("    def Scope \"Cameras\"\n    {\n");
    for (index, cam) in scene.cameras.iter().enumerate() {
        let tracks = Tracks::new(scene, cam, index == 0)?;
        let times = tracks.times(scene, cam, start, end)?;
        let mut samples: Vec<Sample> = Vec::with_capacity(times.len());
        for t in times {
            let (eye, target) = if tracks.auto(cam) {
                let c = camera_at(scene, eval.sample(t), Some(&cam.id)).ok_or("unknown USD camera")?;
                (c.position, c.target)
            } else {
                (
                    tracks
                        .position
                        .as_ref()
                        .and_then(|tr| tr.sample(t))
                        .unwrap_or(cam.position),
                    tracks.target.as_ref().and_then(|tr| tr.sample(t)).unwrap_or(cam.target),
                )
            };
            let mut optics = CameraOptics::default();
            for ch in tracks.optics.iter().flatten() {
                optics.sample_track(ch, t);
            }
            let p = Vec3::from_array(eye);
            let aim = Vec3::from_array(target);
            let distance = (aim - p).length();
            if !distance.is_finite() || distance <= 1e-10 {
                return Err(format!(
                    "USD camera '{}' needs distinct eye and target at frame {t}",
                    cam.id
                ));
            }
            let mut orient = orientation(p, aim, Vec3::from_array(cam.up_at(t)));
            if let Some(prev) = samples.last() {
                if (0..4).map(|k| prev.orient[k] * orient[k]).sum::<f64>() < 0. {
                    orient = orient.map(|v| -v);
                }
            }
            let focal = optics.lens_mm.unwrap_or(cam.lens_mm) * film;
            let fstop = optics.fstop.or(cam.dof_fstop).unwrap_or(0.);
            let focus = optics
                .focus_distance
                .or(cam.dof_focus_dist)
                .unwrap_or(distance)
                .max(1e-6 / unit);
            if ![
                focal,
                cam.sensor_width_mm * film,
                cam.sensor_width_mm * film / aspect,
                focus,
            ]
            .iter()
            .all(|&x| x > 0. && (x as f32).is_normal())
                || !(fstop as f32).is_finite()
            {
                return Err(format!("Invalid USD camera optics for '{}' at frame {t}", cam.id));
            }
            samples.push(Sample {
                time: t,
                eye,
                orient,
                focal,
                fstop: if fstop > 0. { fstop.max(0.1) } else { 0. },
                focus,
            });
        }
        let ident = sanitize_usd_ident(&cam.id, &mut names);
        let _ = writeln!(out, "        def Camera \"{ident}\"\n        {{");
        let aperture = cam.sensor_width_mm * film;
        let _ = writeln!(out, "{INDENT}float horizontalAperture = {aperture}");
        let _ = writeln!(out, "{INDENT}float verticalAperture = {}", aperture / aspect);
        let _ = writeln!(
            out,
            "{INDENT}float2 clippingRange = ({}, {})",
            0.0001 / unit,
            1e4 / unit
        );
        let scalar = |x: f64| x.to_string();
        attribute(out, "float focalLength", &samples, |s| s.focal, scalar);
        attribute(out, "float fStop", &samples, |s| s.fstop, scalar);
        attribute(out, "float focusDistance", &samples, |s| s.focus, scalar);
        attribute(
            out,
            "double3 xformOp:translate",
            &samples,
            |s| s.eye,
            |[x, y, z]| format!("({x}, {y}, {z})"),
        );
        attribute(
            out,
            "quatd xformOp:orient",
            &samples,
            |s| s.orient,
            |[w, x, y, z]| format!("({w}, {x}, {y}, {z})"),
        );
        out.push_str(
            "            uniform token[] xformOpOrder = [\"xformOp:translate\", \"xformOp:orient\"]\n        }\n",
        );
    }
    out.push_str("    }\n\n");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::usda::export_usda_string_with_aspect as stage;
    use neoblender_ir::{Timeline, Units};

    fn fixture() -> Scene {
        let mut s = Scene {
            units: Units::Millimeters,
            timeline: Timeline {
                fps: 25.,
                start_frame: 2,
                end_frame: 6,
            },
            ..Scene::default()
        };
        s.cameras.push(Camera {
            position: [0., 0., 300.],
            target: [0.; 3],
            dof_fstop: Some(2.4),
            ..Camera::default()
        });
        s
    }

    fn track(channel: AnimChannel, ease: Easing) -> AnimTrack {
        AnimTrack {
            target_id: "main".into(),
            channel,
            keyframes: vec![
                Keyframe {
                    frame: 0.,
                    value: [40.; 3],
                    easing: ease,
                },
                Keyframe {
                    frame: 4.5,
                    value: [65.; 3],
                    easing: Easing::Linear,
                },
            ],
        }
    }

    #[test]
    fn camera_gate_uses_tenths_of_stage_units_and_vertical_pose() {
        let mut s = fixture();
        for (unit, lens, width) in [
            (Units::Millimeters, "500", "360"),
            (Units::Centimeters, "50", "36"),
            (Units::Meters, "0.5", "0.36"),
        ] {
            s.units = unit;
            let out = stage(&s, 2.).unwrap();
            assert!(out.contains(&format!("float focalLength = {lens}\n")));
            assert!(out.contains(&format!("float horizontalAperture = {width}\n")));
            assert!(out.contains("float focusDistance = 300\n"));
            assert!(out.contains("float fStop = 2.4\n"));
            assert!(out.contains("quatd xformOp:orient = (1, 0, 0, 0)"));
            assert!(out.contains("framesPerSecond = 25"));
            assert!(!out.contains("xformOp:orient.timeSamples"));
        }
    }

    #[test]
    fn camera_includes_clip_start_and_holds_up_to_fractional_cuts() {
        let mut s = fixture();
        s.animations.push(track(AnimChannel::CameraLens, Easing::Step));
        let out = stage(&s, 0.75).unwrap();
        assert!(out.contains("float verticalAperture = 480"));
        assert!(out.contains("float focalLength = 400\n"));
        assert!(out.contains("float focalLength.timeSamples"));
        assert!(out.contains("2: 400,"));
        assert!(out.contains("4.4999: 400,"));
        assert!(out.contains("4.5: 650,"));
        assert!(!out.contains("focusDistance.timeSamples"));
    }

    #[test]
    fn camera_rejects_degenerate_gates_and_caps_dense_sampling() {
        let mut s = fixture();
        for ratio in [0., -1., f64::NAN, f64::INFINITY] {
            assert!(stage(&s, ratio).is_err());
        }
        s.timeline.end_frame = u32::MAX;
        s.animations.push(track(AnimChannel::CameraFocus, Easing::Linear));
        assert!(stage(&s, 1.).is_ok());
        s.animations[0].keyframes[0].easing = Easing::EaseInOut;
        s.animations[0].keyframes[1].frame = u32::MAX as f64;
        assert!(stage(&s, 1.).unwrap_err().contains("samples"));
        s.animations.clear();
        s.cameras[0].target = s.cameras[0].position;
        assert!(stage(&s, 1.).unwrap_err().contains("eye"));
    }
}
