//! Browser-captured three.js scenes share the ordinary NeoBlender Scene IR.
//! Deforming or topology-changing animation is represented by pooled snapshots,
//! while rigid animation can be lowered to the ordinary sampled timeline.
use neoblender_ir::{
    AnimChannel, AnimTrack, Camera, Easing, Environment, Keyframe, Light, Material, Scene, SceneObject, Timeline,
    TriMesh,
};
use neoblender_render::{pathtracer::CameraSequence, PathTraceOptions, ViewTransform};
use serde::Deserialize;
use std::{
    collections::BTreeMap,
    io::Write,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::Instant,
};

#[derive(Deserialize)]
struct Capture {
    #[serde(default)]
    format: String,
    fps: f64,
    width: u32,
    height: u32,
    meshes: BTreeMap<String, TriMesh>,
    materials: BTreeMap<String, Material>,
    frames: Vec<Frame>,
}
#[derive(Clone, Deserialize)]
struct Frame {
    objects: BTreeMap<String, SceneObject>,
    lights: Vec<Light>,
    cameras: Vec<Camera>,
    environment: Environment,
    render: Render,
}
#[derive(Clone, Deserialize, PartialEq)]
struct Render {
    look: String,
    exposure: f32,
}
const FORMAT: &str = "neoblender-three-capture-v1";
// Find the top-level discriminator even if the writer put it after
// geometry. Serde skips unrecognised fields without allocating a tree
// for every vertex, UV, material and frame.
fn is_capture(input: &[u8]) -> Result<bool, String> {
    #[derive(Deserialize)]
    struct Header {
        #[serde(default)]
        format: serde_json::Value,
    }
    let header: Header = serde_json::from_slice(input).map_err(|e| e.to_string())?;
    Ok(header.format.as_str() == Some(FORMAT))
}

/// Decode directly into the final type for the two common file layouts.
/// Never use a byte match to *accept* a capture. A texture name or a
/// nested extension can contain the same text. On ambiguity or error use
/// the original header parser, including its duplicate-key diagnostics.
enum Document {
    Native(Box<Scene>),
    Capture(Capture),
}

impl Document {
    fn direct(input: &[u8]) -> Option<Self> {
        if !input.trim_ascii_start().starts_with(b"{") {
            return None;
        }
        if memchr::memmem::find(input, br#""format""#).is_some() {
            let clip = serde_json::from_slice::<Capture>(input).ok()?;
            return (clip.format == FORMAT).then_some(Self::Capture(clip));
        }
        // JSON also permits escaped letters in field names, e.g. for\u006dat.
        if memchr::memmem::find(input, br"\u").is_some() {
            return None;
        }
        serde_json::from_slice(input).ok().map(Self::Native)
    }

    fn read(input: &[u8], check: impl FnOnce(bool) -> Result<(), String>) -> Result<Self, String> {
        let direct = Self::direct(input);
        let captured = match &direct {
            Some(doc) => matches!(doc, Self::Capture(_)),
            None => is_capture(input)?,
        };
        check(captured)?;
        match direct {
            Some(Self::Capture(clip)) => clip.validate().map(Self::Capture),
            Some(Self::Native(scene)) => Self::native(scene),
            None if captured => Capture::decode(input).map(Self::Capture),
            None => Self::native(serde_json::from_slice(input).map_err(|e| e.to_string())?),
        }
    }

    fn native(scene: Box<Scene>) -> Result<Self, String> {
        // The summary and exporters both index into positions directly.
        // Reject incomplete geometry before either of them starts writing.
        for (id, mesh) in &scene.meshes {
            let n = mesh.positions.len();
            for (face, triangle) in mesh.indices.iter().enumerate() {
                if let Some(index) = triangle.iter().find(|&&i| i as usize >= n) {
                    return Err(format!(
                        "invalid mesh {id}: face {face} references vertex {index}, expected 0..{n}"
                    ));
                }
            }
        }
        Ok(Self::Native(scene))
    }
}

fn home() -> PathBuf {
    if let Some(dir) = std::env::var_os("NEOBLENDER_THREE_HOME") {
        return PathBuf::from(dir);
    }
    // Fresh clones and relocated prebuilt binaries should use the caller's
    // checkout, not a stale compile-time path on a developer's machine.
    for start in [std::env::current_dir().ok(), std::env::current_exe().ok()]
        .into_iter()
        .flatten()
    {
        for dir in start.ancestors() {
            let helper = dir.join("interop/three");
            if helper.join("capture.mjs").is_file() {
                return helper;
            }
        }
    }
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../interop/three")
}
// The reverse viewer only needs thumbnail references and the source
// projection. Leave pooled geometry and all other frames out of V8.
// RawValue borrows JSON slices from the already validated capture, so
// selecting a frame never builds a second tree of objects or materials.
fn viewer_hints(input: &[u8], index: usize) -> Result<Vec<u8>, String> {
    use serde_json::value::RawValue;

    #[derive(Deserialize)]
    struct Source<'a> {
        #[serde(borrow)]
        frames: Vec<&'a RawValue>,
        #[serde(borrow)]
        textures: Option<&'a RawValue>,
    }
    #[derive(Deserialize, serde::Serialize)]
    #[serde(rename_all = "camelCase")]
    struct Hints<'a> {
        #[serde(borrow)]
        source_camera: Option<&'a RawValue>,
        #[serde(borrow)]
        texture_refs: Option<&'a RawValue>,
    }

    let Source { frames, textures } = serde_json::from_slice(input).map_err(|e| e.to_string())?;
    let frame = frames.get(index).ok_or("missing capture frame")?;
    let hints: Hints<'_> = serde_json::from_str(frame.get()).map_err(|e| e.to_string())?;
    serde_json::to_vec(&(hints, textures)).map_err(|e| e.to_string())
}

fn node(script: &str, args: &[String], payload: Option<Vec<u8>>) -> Result<(), String> {
    let path = home().join(script);
    if !path.is_file() {
        return Err(format!("three.js runtime helper {} not found", path.display()));
    }
    let mut cmd = Command::new("node");
    cmd.arg(&path).args(args);
    // Capture stdout only in JSON mode so spawned helpers cannot corrupt the
    // outer document. Preserve helper diagnostics even on failure.
    // Pipe selected capture metadata without argument-size limits or a
    // temporary manifest. Drain helper diagnostics concurrently with input.
    let json = super::json_mode();
    if json {
        cmd.stdout(Stdio::piped()).stderr(Stdio::piped()).stdin(Stdio::null());
    }
    if payload.is_some() {
        cmd.stdin(Stdio::piped());
    }
    let mut child = cmd.spawn().map_err(|e| format!("Launch Node ({path:?}): {e}"))?;
    let writer = payload.map(|bytes| {
        let mut stdin = child.stdin.take().expect("piped stdin");
        std::thread::spawn(move || stdin.write_all(&bytes))
    });
    let output = child.wait_with_output();
    let sent = writer.map(|w| {
        w.join()
            .unwrap_or_else(|_| Err(std::io::Error::other("input thread failed")))
    });
    let out = output.map_err(|e| format!("Wait for Node ({path:?}): {e}"))?;
    let mut detail = String::new();
    if json {
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        if !stderr.is_empty() {
            eprint!("{stderr}");
            detail = stderr.chars().take(4096).collect();
        }
        if !stdout.is_empty() {
            super::report_field(
                "three",
                serde_json::from_str(&stdout).unwrap_or_else(|_| serde_json::json!({"output":stdout})),
            );
        }
    }
    let status = out.status;
    if status.success() {
        if let Some(Err(err)) = sent {
            return Err(format!("Send viewer metadata: {err}"));
        }
        Ok(())
    } else {
        Err(format!(
            "three.js helper failed: {status} (helper: {})\n{detail}",
            path.display()
        ))
    }
}
fn opt<'a>(args: &'a [String], flags: &[&str]) -> Option<&'a str> {
    args.windows(2)
        .find(|p| flags.contains(&p[0].as_str()))
        .map(|p| p[1].as_str())
}
fn frame_index(args: &[String], count: usize) -> Result<usize, String> {
    let i: usize = opt(args, &["--frame", "-f"])
        .unwrap_or("0")
        .parse()
        .map_err(|_| "capture frame must be an integer")?;
    if i >= count {
        Err(format!("frame {i} outside capture (0..{})", count.saturating_sub(1)))
    } else {
        Ok(i)
    }
}
fn camera_matches_world_up(camera: &Camera, world_up: [f64; 3]) -> bool {
    use neoblender_ir::Vec3;
    let f = (Vec3::from_array(camera.target) - Vec3::from_array(camera.position)).normalized();
    let right = f.cross(Vec3::from_array(world_up)).normalized();
    let reconstructed = right.cross(f).normalized();
    reconstructed.dot(Vec3::from_array(camera.up).normalized()) > 1.0 - 1e-8
}

fn same_lights(a: &[Light], b: &[Light]) -> bool {
    // The sampling basis uses copysign on the light direction. A horizontal
    // sun with -0.0 in Z can produce different rays from one with +0.0.
    use neoblender_ir::LightKind;
    let vectors = |light: &Light| {
        let pair = match light.kind {
            LightKind::Sun { direction, .. } => [direction, [0.; 3]],
            LightKind::Point { position, .. } => [position, [0.; 3]],
            LightKind::Area { position, target, .. } | LightKind::Spot { position, target, .. } => [position, target],
        };
        pair.map(|v| v.map(f64::to_bits))
    };
    a == b && a.iter().map(vectors).eq(b.iter().map(vectors))
}

impl Frame {
    fn into_scene(
        self,
        i: usize,
        fps: f64,
        meshes: &mut BTreeMap<String, TriMesh>,
        materials: &mut BTreeMap<String, Material>,
    ) -> Result<Scene, String> {
        let mut s = Scene {
            objects: self.objects,
            lights: self.lights,
            cameras: self.cameras,
            environment: self.environment,
            capture_display: Some(neoblender_ir::CaptureDisplay {
                look: self.render.look,
                exposure: self.render.exposure,
            }),
            timeline: Timeline {
                fps,
                start_frame: i as u32,
                end_frame: i as u32,
            },
            ..Scene::default()
        };
        for o in s.objects.values() {
            if !s.meshes.contains_key(&o.mesh_id) {
                let m = meshes
                    .remove(&o.mesh_id)
                    .ok_or_else(|| format!("unknown mesh {}", o.mesh_id))?;
                s.meshes.insert(o.mesh_id.clone(), m);
            }
            if !s.materials.contains_key(&o.material_id) {
                let m = materials
                    .remove(&o.material_id)
                    .ok_or_else(|| format!("unknown material {}", o.material_id))?;
                s.materials.insert(o.material_id.clone(), m);
            }
        }
        Ok(s)
    }
}

/// Deciding whether a clip can use the timeline must leave the sampled
/// path intact. Build tracks first, then move just the referenced geometry.
struct RigidTimeline {
    cameras: Vec<Camera>,
    tracks: Vec<AnimTrack>,
}

// Resolve the contact sheet before narrowing the shared assets to the
// selected still. The evaluation pass provides the validated dimensions
// and Studio sample count. It publishes the image in the usual output order.
pub(super) struct CaptureSheet {
    selected: Frame,
    index: usize,
    samples: Option<([usize; 9], BTreeMap<usize, Frame>)>,
}

impl CaptureSheet {
    pub(super) fn render(
        self,
        scene: &mut Scene,
        w: u32,
        h: u32,
        aa: neoblender_render::StudioSamples,
    ) -> Result<neoblender_render::ImageBuffer, String> {
        let fps = scene.timeline.fps;
        let sheet = if let Some((indices, mut samples)) = self.samples {
            neoblender_render::studio::render_snapshot_filmstrip(indices, w, h, |i, opts| {
                let frame = samples.remove(&i).expect("one pose per distinct snapshot");
                let pose = frame.into_scene(i, fps, &mut scene.meshes, &mut scene.materials)?;
                let evaluated = neoblender_kernel::evaluate_frame(&pose, i as f64);
                let img = neoblender_render::render_studio_sampled(&pose, &evaluated, opts, aa);
                scene.meshes.extend(pose.meshes);
                scene.materials.extend(pose.materials);
                Ok(img)
            })?
        } else {
            neoblender_render::render_timeline_filmstrip(scene, w, h, aa)
        };
        *scene = self
            .selected
            .into_scene(self.index, fps, &mut scene.meshes, &mut scene.materials)?;
        Ok(sheet)
    }
}

impl Capture {
    fn decode(input: &[u8]) -> Result<Self, String> {
        let b: Self = serde_json::from_slice(input).map_err(|e| format!("three capture IR: {e}"))?;
        b.validate()
    }
    fn validate(mut self) -> Result<Self, String> {
        if self.frames.is_empty() || !self.fps.is_finite() || self.fps <= 0.0 || self.width == 0 || self.height == 0 {
            return Err("invalid capture duration or dimensions".into());
        }
        for (id, m) in &mut self.meshes {
            if m.positions.is_empty()
                || m.indices.is_empty()
                || m.indices.iter().flatten().any(|i| *i as usize >= m.positions.len())
            {
                return Err(format!("invalid mesh {id}"));
            }
            if m.normals.len() != m.positions.len() {
                m.compute_normals(m.smooth_angle_deg);
            }
            if m.uvs.len() != m.positions.len() {
                m.compute_box_uvs();
            }
        }
        Ok(self)
    }
    // The final snapshot consumes the capture, including all shared
    // meshes. Unreferenced assets are discarded with the capture.
    fn into_scene(mut self, i: usize) -> Result<Scene, String> {
        self.frames
            .swap_remove(i)
            .into_scene(i, self.fps, &mut self.meshes, &mut self.materials)
    }

    fn into_timeline(self, timeline: RigidTimeline) -> Result<Scene, String> {
        let end_frame = self.frames.len() as u32 - 1;
        let mut scene = self.into_scene(0)?;
        scene.cameras = timeline.cameras;
        scene.timeline.end_frame = end_frame;
        scene.animations = timeline.tracks;
        Ok(scene)
    }

    // Use the capture gate for both the fallback projection and every
    // zoom key, even when the viewer only gets a selected snapshot.
    fn into_viewer_scene(self, i: usize) -> Result<(Scene, f64), String> {
        let aspect = self.width as f64 / self.height as f64;
        let scene = match self.rigid() {
            Some(timeline) => self.into_timeline(timeline)?,
            None => self.into_scene(i)?,
        };
        Ok((scene, aspect))
    }

    fn rigid(&self) -> Option<RigidTimeline> {
        let first = &self.frames[0];
        // Timeline targets are names. Never let overlapping identities
        // redirect a second camera's sampled values to the first one.
        let mut ids = std::collections::BTreeSet::new();
        if first.cameras.iter().any(|cam| !ids.insert(&cam.id)) {
            return None;
        }
        for f in &self.frames {
            if f.objects.len() != first.objects.len()
                || !same_lights(&f.lights, &first.lights)
                || f.environment != first.environment
                || f.render != first.render
                || f.cameras.len() != first.cameras.len()
                || f.cameras.iter().zip(&first.cameras).any(|(a, b)| {
                    // The IR has continuous positive optical tracks, but
                    // no change of sensor, projection or pinhole mode.
                    a.id != b.id
                        || a.sensor_width_mm != b.sensor_width_mm
                        || a.auto_frame != b.auto_frame
                        || a.up_keys != b.up_keys
                        || a.dof_focus_dist.is_some() != b.dof_focus_dist.is_some()
                        || a.dof_fstop.is_some() != b.dof_fstop.is_some()
                        || a.lens_mm <= 0.
                        || a.dof_focus_dist.is_some_and(|v| v <= 0.)
                        || a.dof_fstop.is_some_and(|v| v <= 0.)
                        || (a.auto_frame.is_some() && a != b)
                })
                || f.objects.iter().any(|(id, o)| {
                    first.objects.get(id).is_none_or(|p| {
                        o.mesh_id != p.mesh_id
                            || o.material_id != p.material_id
                            || o.visible != p.visible
                            || o.id != p.id
                            || o.parent != p.parent
                            || o.rig_attach != p.rig_attach
                    })
                })
            {
                return None;
            }
        }
        let mut cameras = first.cameras.clone();
        // A normal lookAt orbit has a changing camera-local up vector, but
        // can be represented exactly by one fixed world-up vector. Preserve
        // that animation instead of unnecessarily falling back to snapshots.
        for (i, camera) in cameras.iter_mut().enumerate() {
            // "main" is also a legacy position/target alias for the active camera.
            if i != 0
                && camera.id == "main"
                && self
                    .frames
                    .iter()
                    .any(|f| f.cameras[i].position != camera.position || f.cameras[i].target != camera.target)
            {
                return None;
            }
            let ups_equal = self.frames.iter().all(|f| f.cameras[i].up == camera.up);
            if !ups_equal {
                let world_up = [0.0, 0.0, 1.0];
                if self
                    .frames
                    .iter()
                    .all(|f| camera_matches_world_up(&f.cameras[i], world_up))
                {
                    camera.up = world_up;
                } else {
                    return None; // arbitrary camera roll remains exact per snapshot
                }
            }
        }
        let mut tracks = Vec::new();
        let mut add = |target: &str, channel: AnimChannel, vals: Vec<[f64; 3]>, easing: Easing| {
            if vals.windows(2).any(|p| p[0] != p[1]) {
                tracks.push(AnimTrack {
                    target_id: target.into(),
                    channel,
                    keyframes: vals
                        .into_iter()
                        .enumerate()
                        .map(|(i, value)| Keyframe {
                            frame: i as f64,
                            value,
                            easing,
                        })
                        .collect(),
                });
            }
        };
        for id in first.objects.keys() {
            add(
                id,
                AnimChannel::Translation,
                self.frames
                    .iter()
                    .map(|f| f.objects[id].transform.translation)
                    .collect(),
                Easing::Linear,
            );
            add(
                id,
                AnimChannel::RotationDeg,
                self.frames
                    .iter()
                    .map(|f| f.objects[id].transform.rotation_deg)
                    .collect(),
                Easing::Slerp,
            );
            add(
                id,
                AnimChannel::Scale,
                self.frames.iter().map(|f| f.objects[id].transform.scale).collect(),
                Easing::Linear,
            );
        }
        for (i, c) in first.cameras.iter().enumerate() {
            add(
                &c.id,
                AnimChannel::CameraPos,
                self.frames.iter().map(|f| f.cameras[i].position).collect(),
                Easing::Linear,
            );
            add(
                &c.id,
                AnimChannel::CameraTarget,
                self.frames.iter().map(|f| f.cameras[i].target).collect(),
                Easing::Linear,
            );
            // The presence of each optional field is stable across the
            // capture (checked above). Avoid allocating keys for held values.
            let mut optical = |channel, read: fn(&Camera) -> Option<f64>| {
                let initial = read(c);
                if !self.frames.iter().any(|f| read(&f.cameras[i]) != initial) {
                    return;
                }
                let values = self
                    .frames
                    .iter()
                    .map(|f| [read(&f.cameras[i]).expect("varying optical field present in every frame"); 3])
                    .collect();
                add(&c.id, channel, values, Easing::Linear);
            };
            optical(AnimChannel::CameraLens, |cam| Some(cam.lens_mm));
            optical(AnimChannel::CameraFocus, |cam| cam.dof_focus_dist);
            optical(AnimChannel::CameraFstop, |cam| cam.dof_fstop);
        }
        Some(RigidTimeline { cameras, tracks })
    }
    fn movie(
        &mut self,
        args: &[String],
        path: &str,
        span: &neoblender_render::video::VideoRange,
    ) -> Result<(), String> {
        let first = *span.frames().start() as usize;
        let last = *span.frames().end() as usize;
        let count = last - first + 1;
        let w = opt(args, &["--width", "-W"])
            .and_then(|s| s.parse().ok())
            .unwrap_or(self.width);
        let h = opt(args, &["--height", "-H"])
            .and_then(|s| s.parse().ok())
            .unwrap_or(self.height);
        let preset = opt(args, &["--quality"])
            .map(|q| neoblender_render::quality_samples(q).ok_or("--quality expects draft|preview|final"))
            .transpose()?;
        let samples = opt(args, &["--samples", "-s"])
            .map(|v| super::parse_value("--samples", v))
            .transpose()?
            .or(preset)
            .unwrap_or(neoblender_render::PREVIEW_SPP);
        if samples == 0 {
            return Err("invalid value for --samples, expected a positive number".into());
        }
        let mut device = opt(args, &["--device"])
            .map(|s| neoblender_render::RenderDevice::parse(s).ok_or("--device expects auto, cpu or gpu"))
            .transpose()?
            .unwrap_or_default();
        let explicit_seed = opt(args, &["--seed"])
            .map(|v| super::parse_value("--seed", v))
            .transpose()?;
        let seed = super::requests::sampling_seed(explicit_seed, &mut device, false)?;
        let requested = opt(args, &["--glass-samples"])
            .map(|v| super::parse_value("--glass-samples", v))
            .transpose()?;
        let glass_samples = super::requests::glass_budget(requested, samples, "--glass-samples", &mut device)?;
        super::requests::check_image(w, h)?;
        let denoise = !args.iter().any(|x| x == "--no-denoise");
        if device == neoblender_render::RenderDevice::Gpu {
            // Dynamic captures use independent stills. Check the device before starting FFmpeg.
            neoblender_render::video::VideoSampling::Full.validate_filter(
                w,
                h,
                neoblender_render::VideoMode::PathTrace { samples, denoise },
                neoblender_render::VideoOptions::default(),
                device,
            )?;
        }
        let t = Instant::now();
        // Consume the recordings as we go, lending each frame its referenced assets.
        let mut current: Option<CameraSequence> = None;
        let opts = PathTraceOptions {
            width: w,
            height: h,
            samples,
            denoise,
            device,
            seed,
            glass_samples,
            ..PathTraceOptions::default()
        };
        let look = opt(args, &["--look", "--view-transform"]);
        let exposure = opt(args, &["--exposure"]).and_then(|s| s.parse().ok());
        let frames = std::mem::take(&mut self.frames)
            .into_iter()
            .enumerate()
            .skip(first)
            .take(count)
            .map(|(i, mut f)| {
                let view = ViewTransform::from_str_loose(look.unwrap_or(&f.render.look)).unwrap_or_default();
                let ev = exposure.unwrap_or(f.render.exposure);
                let cameras = std::mem::take(&mut f.cameras);
                // The pool is immutable, so equal objects name equal assets.
                // Animated lights can use the same CPU geometry while each
                // view still gets its own optics, exposure and fresh film.
                if let Some(sequence) = current.as_mut() {
                    let stage = sequence.scene();
                    if f.objects == stage.objects && f.environment == stage.environment {
                        if !same_lights(&stage.lights, &f.lights) {
                            sequence.set_lights(f.lights);
                        }
                        return Ok(sequence.try_render(i as f64, cameras, view, ev)?.0);
                    }
                }
                if let Some(previous) = current.take() {
                    let scene = previous.into_scene();
                    self.meshes.extend(scene.meshes);
                    self.materials.extend(scene.materials);
                }
                let scene = f.into_scene(i, self.fps, &mut self.meshes, &mut self.materials)?;
                let sequence = current.insert(CameraSequence::new(scene, opts.clone()));
                Ok(sequence.try_render(i as f64, cameras, view, ev)?.0)
            });
        neoblender_render::video::encode_rgba_video(frames, w, h, self.fps, Path::new(path))?;
        if let Some(last) = current {
            let scene = last.into_scene();
            self.meshes.extend(scene.meshes);
            self.materials.extend(scene.materials);
        }
        super::traced_artifact(
            Path::new(path),
            "mp4",
            serde_json::json!({"frames":count,"frame_range":[first,last],"width":w,"height":h,"requested_spp":samples,"ms":t.elapsed().as_secs_f64()*1000.0}),
            glass_samples,
            explicit_seed,
            // Without an override the recording may select a different look per frame.
            opt(args, &["--look", "--view-transform"]).and_then(ViewTransform::from_str_loose),
        );
        if !super::json_mode() {
            println!(
                "THREE MP4 {path}: {} frames in {:.2}ms ({:.2} fps)",
                count,
                t.elapsed().as_secs_f64() * 1000.0,
                count as f64 / t.elapsed().as_secs_f64()
            );
        }
        Ok(())
    }
}
pub(super) fn render(input: Vec<u8>, path: &str, args: &[String]) -> Result<(), String> {
    let doc = Document::read(&input, |capture| {
        super::destinations::scene(Some(path), args, None)?;
        if capture {
            if args.last().is_some_and(|s| s == "--seed") || args.iter().filter(|s| *s == "--seed").count() > 1 {
                return Err("--seed expects one unsigned 32-bit number".into());
            }
            if args.last().is_some_and(|s| s == "--glass-samples") {
                return Err("--glass-samples requires a value".into());
            }
        }
        Ok(())
    })?;
    let mut b = match doc {
        Document::Native(scene) => {
            drop(input);
            return super::cmd_eval_scene(args, Some(*scene), None);
        }
        Document::Capture(b) => b,
    };
    // Only baking a sampled Blender file needs the original capture.
    let blend = args.windows(2).any(|pair| match pair[0].as_str() {
        "--out" | "-o" => pair[1].ends_with(".blend"),
        "--to" => pair[1] == "blend",
        "--blend" => true,
        _ => false,
    });
    let animated_export = args.windows(2).any(|pair| match pair[0].as_str() {
        "--out" | "-o" => Path::new(&pair[1])
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ["glb", "usd", "usda"].iter().any(|x| ext.eq_ignore_ascii_case(x))),
        "--to" => pair[1] == "glb",
        _ => false,
    });
    let mut raw = blend.then_some(input);
    let i = frame_index(args, b.frames.len())?;
    let f = &b.frames[i];
    let mut rest = vec![
        "--width".into(),
        b.width.to_string(),
        "--height".into(),
        b.height.to_string(),
        "--look".into(),
        f.render.look.clone(),
        "--exposure".into(),
        f.render.exposure.to_string(),
    ];
    // Use the resident animation pipeline for rigid captures. For topology /
    // material changes render each exact sampled scene instead.
    let movie = super::movie_plan(
        &Timeline {
            start_frame: 0,
            end_frame: b.frames.len() as u32 - 1,
            fps: b.fps,
        },
        args,
    )?;
    // A still needs the requested snapshot only. Building a timeline
    // here used to copy all the meshes twice just to discard the tracks.
    let filmstrip = opt(args, &["--filmstrip"]).is_some();
    let rigid = if movie.is_some() || animated_export || blend || filmstrip {
        b.rigid()
    } else {
        None
    };
    // Captures can take two movie paths and also export a selected
    // still. Load a requested grid before the first of these outputs.
    if let Some(table) = super::agx::source(args)? {
        let traced_still = opt(args, &["--pathtrace", "--pt", "--lights", "--shots"]).is_some();
        if args.iter().any(|a| a == "--revert") || (!traced_still && movie.is_none()) {
            return Err("--agx-lut requires a new traced image or movie".into());
        }
        let uses_table = |view: &str| ViewTransform::from_str_loose(view).is_some_and(super::agx::applies);
        let applies = if let Some(look) = opt(args, &["--look", "--view-transform"]) {
            uses_table(look)
        } else {
            (traced_still && uses_table(&f.render.look))
                || movie.as_ref().is_some_and(|range| {
                    if rigid.is_some() {
                        uses_table(&f.render.look)
                    } else {
                        range
                            .frames()
                            .clone()
                            .any(|n| uses_table(&b.frames[n as usize].render.look))
                    }
                })
        };
        if !applies {
            return Err("--agx-lut requires at least one agx or agx-punchy view".into());
        }
        super::agx::load(table)?;
    }
    let contact = super::requests::contact_arg(args)?;
    let transparent = args.iter().any(|a| a == "--transparent");
    let revert = args.iter().any(|a| a == "--revert");
    let mut device = opt(args, &["--device"])
        .map(|s| neoblender_render::RenderDevice::parse(s).ok_or("--device expects auto, cpu or gpu"))
        .transpose()?
        .unwrap_or_default();
    super::requests::film_background(
        transparent,
        contact,
        opt(args, &["--pathtrace", "--pt"]).is_some() && opt(args, &["--lightmix"]).is_none() && !revert,
        &mut device,
    )?;
    // Capture movies and Blender files are written before cmd_eval_scene
    // gets the selected still. Both movie paths check the device themselves.
    if (blend || movie.is_some()) && !revert && opt(args, &["--region"]).is_some() {
        neoblender_render::region::validate_region_effects()?;
    }
    if blend
        && movie.is_none()
        && !revert
        && opt(args, &["--pathtrace", "--pt", "--lights", "--lightmix", "--shots"]).is_some()
    {
        super::requests::check_still_device(device)?;
    }
    if args
        .iter()
        .any(|a| a.starts_with("--temporal-filter=") && a != "--temporal-filter=centered")
    {
        return Err("expected --temporal-filter or --temporal-filter=centered".into());
    }
    if args
        .iter()
        .any(|a| matches!(a.as_str(), "--temporal-filter" | "--temporal-filter=centered"))
        && (movie.is_none() || rigid.is_none())
    {
        return Err("--temporal-filter requires a rigid Three.js clip and --mp4".into());
    }
    if movie.is_some() {
        for flag in ["--shutter", "--motion-steps"] {
            if args.last().is_some_and(|v| v == flag) || args.iter().filter(|v| *v == flag).count() > 1 {
                return Err(format!("{flag} expects one value"));
            }
        }
        if rigid.is_none() {
            if let Some(value) = opt(args, &["--shutter"]) {
                if super::parse_value::<f32>("--shutter", value)? != 0. {
                    return Err("--shutter requires a rigid Three.js clip for subframe sampling".into());
                }
            }
            if let Some(value) = opt(args, &["--motion-steps"]) {
                if super::parse_value::<u32>("--motion-steps", value)? == 0 {
                    return Err("--motion-steps expects a positive integer".into());
                }
            }
        }
    }
    if movie.is_some() && opt(args, &["--seed"]).is_some() && args.iter().any(|a| a == "--no-temporal") {
        return Err("--seed expects a fixed sequence, incompatible with --no-temporal".into());
    }
    let has_movie = movie.is_some();
    let target = opt(args, &["--mp4"]).zip(movie);
    let (width, height) = (b.width, b.height);
    let animated = rigid.is_some();
    let mut snapshot = None;
    let mut sampled = None;
    let mut scene = if let Some(timeline) = rigid {
        // A companion still without an animated export uses the exact
        // sampled pose (including its original up vector and frame range).
        // Only the pose needs to survive the movie, never a second mesh pool.
        raw = None;
        if !animated_export {
            snapshot = Some(b.frames[i].clone());
        }
        let mut scene = b.into_timeline(timeline)?;
        if let Some((mp4, span)) = target {
            let mut movie_args = rest.clone();
            movie_args.extend(["--mp4".into(), mp4.into(), "--mp4-pathtrace".into()]);
            if args.iter().any(|arg| arg == "--mp4-range") {
                movie_args.extend([
                    "--mp4-range".into(),
                    format!("{}:{}", span.frames().start(), span.frames().end()),
                ]);
            }
            for flags in [
                ["--samples", "-s"],
                ["--glass-samples", "--glass-samples"],
                ["--seed", "--seed"],
                ["--shutter", "--shutter"],
                ["--motion-steps", "--motion-steps"],
                ["--quality", "--quality"],
                ["--width", "-W"],
                ["--height", "-H"],
                ["--look", "--view-transform"],
                ["--exposure", "--exposure"],
                ["--device", "--device"],
            ] {
                if let Some(value) = opt(args, &flags) {
                    movie_args.extend([flags[0].into(), value.into()]);
                }
            }
            for flag in [
                "--no-denoise",
                "--no-temporal",
                "--temporal-filter",
                "--temporal-filter=centered",
            ] {
                if args.iter().any(|a| a == flag) {
                    movie_args.push(flag.into());
                }
            }
            scene = super::eval_returning_scene(&movie_args, Some(scene), None)?;
        }
        scene
    } else if target.is_none() && !filmstrip {
        b.into_scene(i)?
    } else {
        // Preserve at most nine distinct poses, never a second asset pool.
        if filmstrip {
            let last = (b.frames.len() - 1) as u64;
            let indices = std::array::from_fn(|k| ((last * k as u64 + 4) / 8) as usize);
            let mut frames = BTreeMap::new();
            for at in indices {
                frames.entry(at).or_insert_with(|| b.frames[at].clone());
            }
            sampled = Some((indices, frames));
        }
        let selected = if let Some((mp4, span)) = target {
            let selected = b.frames[i].clone();
            b.movie(args, mp4, &span)?;
            selected
        } else {
            b.frames.swap_remove(i)
        };
        if filmstrip {
            snapshot = Some(selected);
            Scene {
                meshes: b.meshes,
                materials: b.materials,
                timeline: Timeline {
                    fps: b.fps,
                    ..Default::default()
                },
                ..Default::default()
            }
        } else {
            selected.into_scene(i, b.fps, &mut b.meshes, &mut b.materials)?
        }
    };
    // The movie was rendered above. Preserve its optional budget for
    // a simultaneous still, but do not pass a lone flag to the exporter.
    let movie_only =
        opt(args, &["--mp4"]).is_some() && opt(args, &["--pathtrace", "--pt", "--lightmix", "--lights"]).is_none();
    let mut j = 0;
    while j < args.len() {
        match args[j].as_str() {
            "--glass-samples" | "--seed" if movie_only => j += 2,
            "--shutter" | "--motion-steps" if has_movie => j += 2,
            "--mp4" | "--mp4-range" | "--agx-lut" => j += 2,
            "--mp4-pathtrace" | "--temporal-filter" | "--temporal-filter=centered" => j += 1,
            "--to" => {
                let target = args.get(j + 1).ok_or("missing --to target")?;
                if !["blend", "glb"].contains(&target.as_str()) {
                    return Err("--to must be blend or glb".into());
                }
                if opt(args, &["--out", "-o"]).is_none() {
                    rest.extend(["--out".into(), format!("capture.{target}")]);
                }
                j += 2;
            }
            _ => {
                rest.push(args[j].clone());
                j += 1;
            }
        }
    }
    // For a baked dynamic capture, glTF cannot represent arbitrary frame-wise
    // topology/visibility. A GLB is explicitly a frame export; the full bundle
    // is retained for MP4 or Blender.
    let rigid = animated.then_some(&scene);
    let out = opt(&rest, &["--out", "-o"]).map(str::to_owned);
    if let Some(p) = out.filter(|p| p.ends_with(".blend")) {
        write_blend(raw.as_deref(), rigid, Path::new(&p), width, height)?;
        rest = strip_out(rest, &p);
    }
    if let Some(p) = opt(&rest, &["--blend"]).map(str::to_owned) {
        write_blend(raw.as_deref(), rigid, Path::new(&p), width, height)?;
        rest = strip_pair(rest, "--blend", &p);
    }
    if rigid.is_none() && animated_export {
        eprintln!("three: incompatible sampled scene changes; GLB/USD exports selected frame only (capture contains all frames)");
    }
    if let Some(frame) = snapshot {
        if filmstrip {
            let sheet = CaptureSheet {
                selected: frame,
                index: i,
                samples: sampled,
            };
            return super::eval_with_sheet(&rest, Some(scene), Some(sheet), None).map(drop);
        }
        scene = frame.into_scene(i, scene.timeline.fps, &mut scene.meshes, &mut scene.materials)?;
    }
    super::cmd_eval_scene(&rest, Some(scene), None)
}
fn strip_out(args: Vec<String>, p: &str) -> Vec<String> {
    strip_pair(strip_pair(args, "--out", p), "-o", p)
}
fn strip_pair(args: Vec<String>, flag: &str, p: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut it = args.into_iter().peekable();
    while let Some(a) = it.next() {
        if a == flag && it.peek().is_some_and(|v| v == p) {
            it.next();
        } else {
            out.push(a);
        }
    }
    out
}
fn write_blend(raw: Option<&[u8]>, rigid: Option<&Scene>, path: &Path, w: u32, h: u32) -> Result<(), String> {
    let bridge = neoblender_bridge::BlenderBridge::discover(None)?;
    bridge.ensure_running()?;
    if let Some(scene) = rigid {
        let ev = neoblender_kernel::evaluate_frame(scene, 0.0);
        let normalized = neoblender_render::prepare_scene_for_blender(scene, &ev, w as f64 / h.max(1) as f64);
        let json = serde_json::to_string(&normalized).map_err(|e| e.to_string())?;
        let literal = serde_json::to_string(&json).map_err(|e| e.to_string())?;
        let code = format!("import json, bpy\nfrom compiler import compile_scene\ncompile_scene(json.loads({literal}))\nscene=bpy.context.scene\nscene.render.resolution_x={w}\nscene.render.resolution_y={h}\nscene.render.resolution_percentage=100\n");
        bridge.exec_bpy(&code, Some(path))?;
        super::artifact(path, "blend", serde_json::json!({"timeline":"rigid"}));
        if !super::json_mode() {
            println!("THREE BLEND {}: editable rigid timeline", path.display());
        }
        return Ok(());
    }
    let py = include_str!("../../../interop/three/bake_blend.py");
    let raw = std::str::from_utf8(raw.ok_or("missing Three.js capture")?).map_err(|e| e.to_string())?;
    let literal = serde_json::to_string(raw).map_err(|e| e.to_string())?;
    let code = format!("import json\nNB_CAPTURE = json.loads({literal})\nNB_SIZE = ({w}, {h})\n{py}");
    bridge.exec_bpy(&code, Some(path))?;
    super::artifact(path, "blend", serde_json::json!({"timeline":"sampled"}));
    if !super::json_mode() {
        println!("THREE BLEND {}: fully sampled timeline", path.display());
    }
    Ok(())
}
pub fn run(args: &[String]) -> Result<(), String> {
    let source = args
        .get(1)
        .ok_or("usage: neoblender three import|export <source> [--out path]")?;
    match args.first().map(String::as_str) {
        Some("import") => {
            node("capture.mjs", &args[1..], None)?;
            super::artifact(
                Path::new(opt(args, &["--out"]).unwrap_or("capture.json")),
                "three_capture",
                serde_json::json!({}),
            );
            Ok(())
        }
        Some("export") => {
            let out = Path::new(opt(args, &["--out", "-o"]).unwrap_or("three-viewer"));
            std::fs::create_dir_all(out).map_err(|e| e.to_string())?;
            let glb = out.join("raw.glb");
            let mut hints = None;
            if source.ends_with(".blend") {
                let b = neoblender_bridge::BlenderBridge::discover(None)?;
                b.ensure_running()?;
                let absolute = std::fs::canonicalize(source).map_err(|e| e.to_string())?;
                let dest = std::fs::canonicalize(out).map_err(|e| e.to_string())?.join("raw.glb");
                let src = serde_json::to_string(&absolute.to_string_lossy()).map_err(|e| e.to_string())?;
                let dst = serde_json::to_string(&dest.to_string_lossy()).map_err(|e| e.to_string())?;
                b.exec_bpy(&format!("import bpy\nbpy.ops.wm.open_mainfile(filepath={src}, use_scripts=False)\nbpy.ops.export_scene.gltf(filepath={dst}, export_format='GLB', export_cameras=True, export_lights=True, export_animations=True, export_import_convert_lighting_mode='COMPAT')"), None)?;
            } else {
                let input = std::fs::read(source).map_err(|e| e.to_string())?;
                let (scene, aspect) = match Document::read(&input, |_| Ok(()))? {
                    Document::Native(scene) => (*scene, 4. / 3.),
                    Document::Capture(b) => {
                        let i = frame_index(args, b.frames.len())?;
                        hints = Some(viewer_hints(&input, i)?);
                        b.into_viewer_scene(i)?
                    }
                };
                drop(input);
                neoblender_export::export_with_aspect(&scene, &glb, None, aspect)?;
                // Three.js PMREM needs a non-degenerate, power-of-two
                // equirectangular map, even for a constant world. Bake strength
                // into the texels instead of exporting the pre-strength cache.
                let map = neoblender_render::envmap::EnvMap::from_environment(&scene.environment);
                let (w, h) = (map.width.max(64), map.height.max(32));
                let source_pixels = map.world_pixels();
                let pixels = (0..h)
                    .flat_map(|y| (0..w).map(move |x| (x, y)))
                    .map(|(x, y)| {
                        source_pixels[(y * map.height / h) * map.width + x * map.width / w].map(|v| v * map.strength)
                    })
                    .collect::<Vec<_>>();
                neoblender_render::envmap::write_hdr(&out.join("environment.hdr"), w, h, &pixels)?;
            }
            let mut pack_args = vec![out.to_string_lossy().into_owned()];
            if !source.ends_with(".blend") {
                pack_args.push(source.clone());
                pack_args.push(opt(args, &["--frame", "-f"]).unwrap_or("0").into());
                pack_args.push(if hints.is_some() { "--hints-stdin" } else { "--native" }.into());
            }
            node("pack.mjs", &pack_args, hints)?;
            for name in [
                "index.html",
                "scene.glb",
                "raw.glb",
                "environment.hdr",
                "conversion.json",
            ] {
                super::artifact(&out.join(name), "three_export", serde_json::json!({}));
            }
            Ok(())
        }
        _ => Err("usage: neoblender three import|export <source> [--out path]".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packer_receives_only_the_selected_viewer_metadata() {
        let source = br#"{
            "meshes":{"huge":{"positions":[[1,2,3]]}},
            "frames":[
                {"sourceCamera":{"fov":30},"textureRefs":{"other":"unused"}},
                {"sourceCamera":{"fov":42},"textureRefs":{"box":{"key":"a"}},"objects":{"huge":{}}}
            ],
            "textures":[{"key":"a","file":"assets/1.png"}]
        }"#;
        let bytes = viewer_hints(source, 1).unwrap();
        let value: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(
            value,
            serde_json::json!([
                {"sourceCamera":{"fov":42},"textureRefs":{"box":{"key":"a"}}},
                [{"key":"a","file":"assets/1.png"}]
            ])
        );
        assert!(viewer_hints(source, 2).is_err());
        let empty = viewer_hints(br#"{"frames":[{}]}"#, 0).unwrap();
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&empty).unwrap(),
            serde_json::json!([{"sourceCamera": null, "textureRefs": null}, null])
        );
    }

    fn zoom_capture() -> Capture {
        let frames = (0..3)
            .map(|i| {
                let f = i as f64;
                let active = Camera {
                    id: "orbit".into(),
                    position: [4. + f, -4., 3.],
                    lens_mm: 35. + 12. * f,
                    dof_focus_dist: Some(4. + f),
                    dof_fstop: Some(1. + 0.5 * f),
                    ..Camera::default()
                };
                // A non-active camera named "main" must not change the
                // optical settings of the first camera.
                let second = Camera {
                    lens_mm: 60. - 6. * f,
                    ..Camera::default()
                };
                Frame {
                    objects: BTreeMap::new(),
                    lights: vec![],
                    cameras: vec![active, second],
                    environment: Environment::default(),
                    render: Render {
                        look: "agx".into(),
                        exposure: 0.,
                    },
                }
            })
            .collect();
        Capture {
            format: FORMAT.into(),
            fps: 24.,
            width: 90,
            height: 60,
            meshes: BTreeMap::new(),
            materials: BTreeMap::new(),
            frames,
        }
    }

    #[test]
    fn viewer_preserves_capture_gate_for_zoom_and_selected_snapshot() {
        let (scene, aspect) = zoom_capture().into_viewer_scene(1).unwrap();
        assert_eq!(aspect, 1.5);
        assert_eq!(scene.timeline.start_frame, 0);
        assert_eq!(scene.timeline.end_frame, 2);
        let mut capture = zoom_capture();
        (capture.width, capture.height) = (90, 160);
        capture.frames[1].render.exposure = 1.;
        let (scene, aspect) = capture.into_viewer_scene(1).unwrap();
        assert_eq!(aspect, 9. / 16.);
        assert_eq!(scene.timeline.start_frame, 1);
        assert_eq!(scene.timeline.end_frame, 1);
        assert_eq!(scene.cameras[0].lens_mm, 47.);
    }

    #[test]
    fn zoom_and_focus_preserve_every_camera_and_interpolate_subframes() {
        let clip = zoom_capture();
        let expected = clip.frames.clone();
        let timeline = clip.rigid().unwrap();
        let scene = clip.into_timeline(timeline).unwrap();
        assert_eq!(scene.timeline.end_frame, 2);
        assert_eq!(scene.animations.len(), 5);
        for (i, f) in expected.iter().enumerate() {
            let ev = neoblender_kernel::evaluate_frame(&scene, i as f64);
            for camera in &f.cameras {
                let result = neoblender_kernel::camera_at(&scene, &ev, Some(&camera.id)).unwrap();
                assert_eq!(&result, camera);
            }
        }
        let ev = neoblender_kernel::evaluate_frame(&scene, 0.5);
        let cam = neoblender_kernel::camera_at(&scene, &ev, None).unwrap();
        assert_eq!(cam.position[0], 4.5);
        assert_eq!(cam.lens_mm, 41.);
        assert_eq!(cam.dof_focus_dist, Some(4.5));
        assert_eq!(cam.dof_fstop, Some(1.25));
        assert_eq!(
            neoblender_kernel::camera_at(&scene, &ev, Some("main")).unwrap().lens_mm,
            57.
        );
    }

    #[test]
    fn focus_only_capture_retains_focus_and_omits_constant_fields() {
        let mut clip = zoom_capture();
        for f in &mut clip.frames {
            f.cameras.truncate(1);
            let c = &mut f.cameras[0];
            c.lens_mm = 38.;
            c.position = [4., -4., 3.];
            c.dof_fstop = Some(2.);
        }
        let timeline = clip.rigid().unwrap();
        let scene = clip.into_timeline(timeline).unwrap();
        assert_eq!(scene.animations.len(), 1);
        assert_eq!(scene.animations[0].channel, AnimChannel::CameraFocus);
        let ev = neoblender_kernel::evaluate_frame(&scene, 2.);
        assert_eq!(ev.camera_optics.focus_distance, Some(6.));
        assert!(ev.camera_optics.fstop.is_none());
        assert!(ev.camera_optics.lens_mm.is_none());
    }

    #[test]
    fn sampled_lights_preserve_the_sign_of_horizontal_sun_directions() {
        let mut clip = zoom_capture();
        for frame in &mut clip.frames {
            frame.lights.push(Light {
                id: "sun".into(),
                kind: neoblender_ir::LightKind::Sun {
                    direction: [0., 1., 0.],
                    angle_deg: 3.,
                },
                energy: 2.,
                color: [1.; 3],
            });
        }
        assert!(clip.rigid().is_some());
        if let neoblender_ir::LightKind::Sun { direction, .. } = &mut clip.frames[1].lights[0].kind {
            direction[2] = -0.;
        }
        assert!(clip.rigid().is_none());
    }

    #[test]
    fn incompatible_optical_changes_keep_sampled_scenes() {
        let changes: [fn(&mut Camera); 8] = [
            |c| c.id = "other".into(),
            |c| c.sensor_width_mm = 24.,
            |c| c.dof_fstop = None,
            |c| c.dof_focus_dist = None,
            |c| c.dof_focus_dist = Some(0.),
            |c| c.dof_fstop = Some(-1.),
            |c| c.lens_mm = 0.,
            |c| c.up = [1., 0., 0.],
        ];
        for change in changes {
            let mut clip = zoom_capture();
            change(&mut clip.frames[1].cameras[0]);
            assert!(clip.rigid().is_none());
        }
        let mut clip = zoom_capture();
        clip.frames[1].cameras[1].target = [0.; 3];
        assert!(clip.rigid().is_none());
        let mut clip = zoom_capture();
        for frame in &mut clip.frames {
            frame.cameras[0].id = "main".into();
        }
        assert!(clip.rigid().is_none());
    }

    #[test]
    fn discriminator_only_reads_the_top_level_even_after_mesh_data() {
        assert!(!is_capture(br#"{"nested":{"format":"neoblender-three-capture-v1"}}"#).unwrap());
        assert!(
            is_capture(br#"{"meshes":{"m":{"positions":[[0,0,0]]}},"format":"neoblender-three-capture-v1"}"#).unwrap()
        );
        assert!(is_capture(br#"{"for\u006dat":"neoblender-three-capture-v1"}"#).unwrap());
        assert!(!is_capture(br#"{"format":null}"#).unwrap());
        assert!(is_capture(br#"{"format":"a","format":"b"}"#).is_err());
        assert!(is_capture(br#"{"format":"neoblender-three-capture-v1","frames":[}"#).is_err());
        assert!(is_capture(br#"{} []"#).is_err());
    }

    #[test]
    fn typed_decode_checks_the_discriminator_and_payload_regardless_of_field_order() {
        let native = serde_json::to_string(&Scene::default()).unwrap();
        assert!(matches!(Document::direct(native.as_bytes()), Some(Document::Native(_))));
        let read = |s: &str| Document::read(s.as_bytes(), |_| Ok(()));
        let head = r#"{"fps":24,"width":800,"height":600,"meshes":{},"materials":{},"frames":[]"#;
        let tagged = format!(r#"{head},"format":"{FORMAT}"}}"#);
        assert!(matches!(
            Document::direct(tagged.as_bytes()),
            Some(Document::Capture(_))
        ));
        for text in [tagged.clone(), tagged.replace("format", r"for\u006dat")] {
            assert!(matches!(read(&text), Err(msg) if msg.contains("duration or dimensions")));
            // Keep output preflight ahead of semantic validation.
            assert!(matches!(
                Document::read(text.as_bytes(), |capture| {
                    assert!(capture);
                    Err("destination conflict".into())
                }),
                Err(msg) if msg == "destination conflict"
            ));
        }
        let prefix = &native[..native.len() - 1];
        let extra = format!(r#"{prefix},"nested":{{"format":"{FORMAT}"}}}}"#);
        assert!(matches!(read(&extra), Ok(Document::Native(_))));
        let dup = format!(r#"{prefix},"format":null,"for\u006dat":"{FORMAT}"}}"#);
        assert!(matches!(read(&dup), Err(msg) if msg.contains("duplicate field")));
        assert!(read(&(tagged + "[]")).is_err());
        assert!(read(r#"{"format":"neoblender-three-capture-v1","frames":[}"#).is_err());
    }

    #[test]
    fn native_documents_validate_mesh_indices_after_preflight() {
        let mut session = neoblender_dsl::SceneSession::new();
        session.eval_script("p=box(1,2,3)", true).unwrap();
        let (id, mesh) = session.scene.meshes.iter_mut().next().unwrap();
        let n = mesh.positions.len();
        mesh.indices.last_mut().unwrap()[2] = n as u32;
        let expected = format!("invalid mesh {id}:");
        let native = serde_json::to_string(&session.scene).unwrap();
        let nested = format!(r#"{{"nested":{{"format":"unknown"}},{}"#, &native[1..]);
        for doc in [native, nested] {
            let input = doc.as_bytes();
            assert!(matches!(Document::read(input, |_| Ok(())), Err(e)
                if e.starts_with(&expected) && e.contains(&format!("vertex {n}"))));
            assert!(matches!(Document::read(input, |_| Err("conflict".into())), Err(e) if e == "conflict"));
        }
    }

    #[test]
    fn final_capture_snapshot_moves_shared_geometry_and_discards_unused_entries() {
        let mut session = neoblender_dsl::SceneSession::new();
        session
            .eval_script(r#"p=box(1,2,3) | mat("matte_black")"#, true)
            .unwrap();
        let s = session.scene;
        let mut objs = s.objects.clone();
        let mut second = objs.values().next().unwrap().clone();
        second.transform.translation = [5., 1., 2.];
        objs.insert("duplicate".into(), second);
        let frame = |objects: &BTreeMap<String, SceneObject>| {
            serde_json::json!({
                "objects":objects,"cameras":s.cameras,"lights":s.lights,"environment":s.environment,
                "render":{"look":"agx","exposure":1.25}
            })
        };
        let bytes = serde_json::to_vec(&serde_json::json!({
            "format":FORMAT,"fps":30,"width":64,"height":48,
            "meshes":s.meshes,"materials":s.materials,"frames":[frame(&s.objects),frame(&objs)]
        }))
        .unwrap();
        let mut b = Capture::decode(&bytes).unwrap();
        let id = &objs.values().next().unwrap().mesh_id;
        let original = b.meshes[id].positions.as_ptr();
        b.meshes.insert("extra".into(), b.meshes[id].clone());
        assert!(b.rigid().is_none());
        let loan = b.frames[1]
            .clone()
            .into_scene(1, b.fps, &mut b.meshes, &mut b.materials)
            .unwrap();
        assert_eq!(loan.meshes[id].positions.as_ptr(), original);
        assert_eq!(loan.meshes.len(), 1);
        assert_eq!(b.meshes.len(), 1);
        let expected = serde_json::to_vec(&loan).unwrap();
        b.meshes.extend(loan.meshes);
        b.materials.extend(loan.materials);
        let selected = b.into_scene(1).unwrap();
        assert_eq!(selected.meshes[id].positions.as_ptr(), original);
        assert_eq!(selected.meshes.len(), 1);
        assert_eq!(selected.objects.len(), 2);
        assert_eq!(selected.timeline.start_frame, 1);
        assert_eq!(serde_json::to_vec(&selected).unwrap(), expected);

        let mut clip = Capture::decode(&bytes).unwrap();
        clip.frames[0].objects = objs.clone();
        clip.frames[1]
            .objects
            .get_mut("duplicate")
            .unwrap()
            .transform
            .translation[1] += 0.5;
        let original = clip.meshes[id].positions.as_ptr();
        clip.meshes.insert("unused".into(), clip.meshes[id].clone());
        let timeline = clip.rigid().unwrap();
        let scene = clip.into_timeline(timeline).unwrap();
        assert_eq!(scene.meshes.len(), 1);
        assert_eq!(scene.meshes[id].positions.as_ptr(), original);
        assert_eq!(scene.animations.len(), 1);
        assert_eq!(scene.timeline.end_frame, 1);
    }
}
