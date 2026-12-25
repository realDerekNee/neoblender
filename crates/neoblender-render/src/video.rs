use crate::pathtracer::{AnimRenderStats, AnimSequenceRenderer, PendingAnimFrame, RenderDevice};
use crate::studio::{render_studio, StudioOptions, StudioView};
use neoblender_ir::{EvaluatedFrame, Scene};
use rayon::prelude::*;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

// The entire sampled scene/camera state must be exactly unchanged. A static
// primary surface alone is not proof that its indirect illumination or shadow
// visibility is unchanged, so partial dynamic regions are deliberately excluded.
#[cfg(target_os = "macos")]
pub(crate) fn same_radiance_state(a: &EvaluatedFrame, b: &EvaluatedFrame) -> bool {
    a.object_world == b.object_world
        && a.object_aabb == b.object_aabb
        && a.bone_world == b.bone_world
        && a.camera_pos == b.camera_pos
        && a.camera_target == b.camera_target
        && a.scene_aabb == b.scene_aabb
}

// Avoid calibrating on holds and two-frame glass oscillations. Slot changes
// preserve the same adjacent-frame sampling history on the trace queue.
pub(crate) fn continuous_refraction(scene: &Scene, frames: &[EvaluatedFrame]) -> bool {
    frames.len() >= 3
        && scene.objects.iter().any(|(name, obj)| {
            obj.visible
                && scene
                    .materials
                    .get(&obj.material_id)
                    .is_some_and(|m| m.transmission > 1e-5)
                && frames.windows(3).all(|f| {
                    match (
                        f[0].object_world.get(name),
                        f[1].object_world.get(name),
                        f[2].object_world.get(name),
                    ) {
                        (Some(a), Some(b), Some(c)) => a != b && b != c && a != c,
                        _ => false,
                    }
                })
        })
}

pub(crate) fn can_probe_geometry(scene: &Scene, frames: &[EvaluatedFrame]) -> bool {
    // A skin can change the flattened triangle count across poses.
    // Do not resume a dormant geometry buffer with a different layout.
    let skinned = scene
        .objects
        .values()
        .any(|o| o.visible && o.rig_attach.as_ref().is_some_and(|r| r.bone_name.is_none()));
    !skinned
        && frames.len() >= 3
        && (continuous_refraction(scene, frames)
            || (!scene.materials.values().any(|m| m.transmission > 1e-5)
                && frames.windows(2).all(|p| p[0].object_world != p[1].object_world)))
}

#[derive(Debug, Clone, Copy)]
pub enum VideoMode {
    Studio,
    PathTrace { samples: u32, denoise: bool },
}

/// Additional rendering controls for path-traced video sequences.
#[derive(Debug, Clone, Copy)]
pub struct VideoOptions {
    /// Shutter duration in frames (`0.0` = sharp instantaneous frame, `0.5` = 180-degree cinema motion blur).
    pub shutter: f32,
    /// Number of stratified sub-frame steps for object motion blur when `shutter > 0.0`.
    pub motion_steps: u32,
    /// Enable screen-space temporal reprojection + variance-clamped filtering to eliminate denoiser flicker.
    pub temporal_stability: bool,
}

impl Default for VideoOptions {
    fn default() -> Self {
        Self {
            shutter: 0.0,
            motion_steps: 4,
            temporal_stability: true,
        }
    }
}

// In a path-traced pipe, frames arrive slowly enough to encode while
// tracing. A full encoder lookahead can hold an entire short film until
// EOF. Budget a quarter of the shot, with two to four groups of up to
// three B-frames plus a reference. Leave preview and GIF encoders alone.
fn pathtrace_lookahead(mode: VideoMode, frames: usize) -> Option<usize> {
    if !matches!(mode, VideoMode::PathTrace { .. }) || frames <= 8 {
        return None;
    }
    Some(frames.div_ceil(4).clamp(8, 16))
}

pub(crate) fn render_stills(
    scene: &Scene,
    frames: &[EvaluatedFrame],
    opts: &crate::PathTraceOptions,
    stdin: &mut dyn Write,
    anim_stats: &mut AnimRenderStats,
) -> Result<(), String> {
    frames.iter().try_for_each(|frame| {
        let start = std::time::Instant::now();
        let (image, st) = crate::render_pathtrace_with_stats(scene, frame, opts);
        let ms = start.elapsed().as_secs_f64() * 1e3;
        anim_stats.frames_rendered += 1;
        anim_stats.denoiser = st.denoiser;
        anim_stats.filter_host_ms += st.denoise_ms;
        if st.device == "cpu" {
            anim_stats.cpu_frames += 1;
            anim_stats.render_cpu_ms += ms;
        } else {
            anim_stats.single_frame_gpu_frames += 1;
            anim_stats.single_frame_gpu_ms += ms;
        }
        let write = std::time::Instant::now();
        stdin
            .write_all(&image.rgba)
            .map_err(|e| format!("writing still frame: {e}"))?;
        anim_stats.write_ms += write.elapsed().as_secs_f64() * 1e3;
        Ok(())
    })
}
// The film benchmark can keep one rolling window while the downstream
// encoder uses exactly the same independent GOPs as the reference.
#[cfg(target_os = "macos")]
#[doc(hidden)]
pub use crate::metal_post::transport::render as render_transport_rgba;
#[cfg(target_os = "macos")]
mod choose;
#[cfg(target_os = "macos")]
pub use choose::render_auto_rgba;
#[cfg(target_os = "macos")]
mod coverage;
#[cfg(target_os = "macos")]
pub use coverage::shot_coverage;

fn find_ffmpeg() -> &'static str {
    if Path::new("/opt/homebrew/bin/ffmpeg").exists() {
        "/opt/homebrew/bin/ffmpeg"
    } else if Path::new("/usr/local/bin/ffmpeg").exists() {
        "/usr/local/bin/ffmpeg"
    } else {
        "ffmpeg"
    }
}

/// Render an animation sequence to H.264 MP4 (or palette-optimized GIF if `.gif` extension)
/// by streaming raw RGBA frames directly into `ffmpeg` stdin.
pub fn render_video_mp4(
    scene: &Scene,
    frames: &[EvaluatedFrame],
    width: u32,
    height: u32,
    mode: VideoMode,
    out_path: &Path,
) -> Result<(), String> {
    let opts = VideoOptions {
        shutter: neoblender_ir::envvar::var("SHUTTER")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.0),
        motion_steps: neoblender_ir::envvar::var("MOTION_STEPS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(4),
        temporal_stability: neoblender_ir::envvar::var("TEMPORAL").map_or(true, |v| v != "0"),
    };
    render_video_mp4_with_options(scene, frames, None, width, height, mode, opts, out_path).map(|_| ())
}

/// Render an animation sequence with explicit motion-blur shutter and temporal-stability controls.
/// When `eval_at` is provided and `opts.shutter > 0.0`, fractional sub-frames are evaluated for true
/// multi-step object + camera motion blur using incremental per-frame BVH refits.
#[allow(clippy::too_many_arguments)]
pub fn render_video_mp4_with_options(
    scene: &Scene,
    frames: &[EvaluatedFrame],
    eval_at: Option<&dyn Fn(f64) -> EvaluatedFrame>,
    width: u32,
    height: u32,
    mode: VideoMode,
    vopts: VideoOptions,
    out_path: &Path,
) -> Result<AnimRenderStats, String> {
    render_video_mp4_on_device(
        scene,
        frames,
        eval_at,
        width,
        height,
        mode,
        vopts,
        RenderDevice::Auto,
        out_path,
    )
}

/// Like [`render_video_mp4_with_options`], with a per-render path-tracer device
/// preference. Studio previews always run on the CPU.
#[allow(clippy::too_many_arguments)]
pub fn render_video_mp4_on_device(
    scene: &Scene,
    frames: &[EvaluatedFrame],
    eval_at: Option<&dyn Fn(f64) -> EvaluatedFrame>,
    width: u32,
    height: u32,
    mode: VideoMode,
    vopts: VideoOptions,
    device: RenderDevice,
    out_path: &Path,
) -> Result<AnimRenderStats, String> {
    render_video_mp4_with_display(
        scene,
        frames,
        eval_at,
        width,
        height,
        mode,
        vopts,
        device,
        crate::ViewTransform::AgX,
        0.,
        out_path,
    )
}

/// Like [`render_video_mp4_on_device`] with an explicit still-compatible
/// display transform and exposure in stops for path-traced frames.
#[allow(clippy::too_many_arguments)]
pub fn render_video_mp4_with_display(
    scene: &Scene,
    frames: &[EvaluatedFrame],
    eval_at: Option<&dyn Fn(f64) -> EvaluatedFrame>,
    width: u32,
    height: u32,
    mode: VideoMode,
    vopts: VideoOptions,
    device: RenderDevice,
    view: crate::ViewTransform,
    exposure: f32,
    out_path: &Path,
) -> Result<AnimRenderStats, String> {
    render_video_mp4_with_sampling(
        scene,
        frames,
        eval_at,
        width,
        height,
        mode,
        vopts,
        device,
        view,
        exposure,
        VideoSampling::Full,
        out_path,
    )
}

/// Whether the standard Metal movie can spend fewer new paths by borrowing
/// raw radiance. This is independent of stabilizing the denoised output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VideoSampling {
    Full,
    Preview,
}

impl VideoSampling {
    fn reuse(self, setting: Option<&str>) -> bool {
        match setting {
            Some(value) => value == "1",
            None => self == Self::Preview,
        }
    }
}

/// Like [`render_video_mp4_with_display`], with an explicit preview policy.
/// An explicit NB_ANIM_TEMPORAL_REUSE overrides the policy. The separate
/// NB_VIDEO_DENOISE=temporal pass uses its own adaptive budgets.
#[allow(clippy::too_many_arguments)]
pub fn render_video_mp4_with_sampling(
    scene: &Scene,
    frames: &[EvaluatedFrame],
    eval_at: Option<&dyn Fn(f64) -> EvaluatedFrame>,
    width: u32,
    height: u32,
    mode: VideoMode,
    vopts: VideoOptions,
    device: RenderDevice,
    view: crate::ViewTransform,
    exposure: f32,
    sampling: VideoSampling,
    out_path: &Path,
) -> Result<AnimRenderStats, String> {
    if frames.is_empty() {
        return Err("Cannot render video: frames slice is empty".to_string());
    }
    if width == 0 || height == 0 {
        return Err(format!("Invalid video dimensions: {}x{}", width, height));
    }

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() && !parent.exists() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create output directory {:?}: {}", parent, e))?;
        }
    }

    let fps = if scene.timeline.fps.is_finite() && scene.timeline.fps > 0.0 {
        scene.timeline.fps.clamp(1.0, 120.0)
    } else {
        30.0
    };

    let is_gif = out_path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.eq_ignore_ascii_case("gif"))
        .unwrap_or(false);

    let path_traced = matches!(mode, VideoMode::PathTrace { .. });
    // Ray visibility lives in the still renderer's per-object material copies: such scenes render frame by frame.
    let stills = path_traced
        && vopts.shutter <= 1e-4
        && (neoblender_ir::envvar::var("VIDEO_DENOISE").as_deref() == Ok("still") || !scene.ray_visibility.is_empty());
    let temporal = cfg!(target_os = "macos")
        && vopts.shutter <= 1e-4
        && vopts.temporal_stability
        && device.resolve() != RenderDevice::Cpu
        && matches!(
            mode,
            VideoMode::PathTrace {
                samples: 8..,
                denoise: true
            }
        )
        && !crate::pathtracer::denoise_disabled_by_env()
        && neoblender_ir::envvar::var("VIDEO_DENOISE").as_deref() == Ok("temporal");
    let rgb = path_traced && neoblender_ir::envvar::var("VIDEO_RGB").map_or(stills || temporal, |v| v == "1");

    #[cfg(target_os = "macos")]
    let shot = match mode {
        VideoMode::PathTrace { denoise: true, .. } if !is_gif && vopts.temporal_stability => {
            crate::metal_post::shot::plan(scene, frames, width, height, vopts.shutter, device)?
        }
        _ => None,
    };

    #[cfg(target_os = "macos")]
    let transport = match neoblender_ir::envvar::var("ANIM_TRANSPORT") {
        Ok(spec)
            if !is_gif
                && shot.is_none()
                && matches!(mode, VideoMode::PathTrace { denoise: true, .. })
                && device.resolve() != RenderDevice::Cpu
                && vopts.shutter == 0. =>
        {
            Some(spec)
        }
        Ok(_) => return Err("transport requires an isolated, denoised Metal video with zero shutter".into()),
        Err(_) => None,
    };
    #[cfg(target_os = "macos")]
    let shot_display = if shot.is_some() || transport.is_some() {
        crate::metal_post::MetalPost::display_params(view, exposure)
            .ok_or("selected experimental video path does not support this view transform")?
    } else {
        [1., 0., 0., 0.]
    };
    #[cfg(target_os = "macos")]
    if (stills || temporal) && (shot.is_some() || transport.is_some()) {
        return Err("select only one of NB_VIDEO_DENOISE, NB_ANIM_SHOT or NB_ANIM_TRANSPORT".into());
    }
    let ffmpeg = find_ffmpeg();
    let size_arg = format!("{}x{}", width, height);
    let fps_arg = format!("{:.3}", fps);

    let mut cmd = Command::new(ffmpeg);
    cmd.args([
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgba",
        "-video_size",
        &size_arg,
        "-framerate",
        &fps_arg,
        "-i",
        "pipe:0",
    ]);

    if is_gif {
        cmd.args([
            "-vf",
            "split[s0][s1];[s0]palettegen=stats_mode=diff[p];[s1][p]paletteuse=dither=bayer",
        ]);
    } else if rgb {
        // Preserve the displayed RGB bytes, even on saturated one-pixel
        // highlights. No 4:2:0 chroma resampling or limited-range roundtrip.
        cmd.args([
            "-c:v",
            "libx264rgb",
            "-pix_fmt",
            "rgb24",
            "-crf",
            "0",
            "-preset",
            "ultrafast",
            "-movflags",
            "+faststart",
        ]);
    } else {
        cmd.args([
            "-vf",
            "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "18",
            "-preset",
            "fast",
            "-movflags",
            "+faststart",
        ]);
        if let Some(depth) = pathtrace_lookahead(mode, frames.len()) {
            if neoblender_ir::envvar::var("ANIM_BOUNDED_LOOKAHEAD").map_or(true, |v| v != "0") {
                cmd.arg("-x264-params")
                    .arg(format!("rc-lookahead={depth}:sync-lookahead=0"));
            }
        }
    }

    cmd.arg(out_path)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Failed to spawn ffmpeg ({}): {}", ffmpeg, e))?;

    let mut stdin = child
        .stdin
        .take()
        .ok_or_else(|| "Failed to open ffmpeg stdin pipe".to_string())?;

    let mut anim_stats = AnimRenderStats::default();
    let write_res: Result<(), String> = match mode {
        VideoMode::Studio => {
            // Render in parallel chunks so multi-core speed is high while memory stays bounded
            let view = if !scene.cameras.is_empty() {
                StudioView::Camera
            } else {
                StudioView::Iso
            };
            let opts = StudioOptions {
                width,
                height,
                view,
                wireframe: false,
                show_axes: false,
                show_labels: false,
                ssao: true,
            };
            let mut res = Ok(());
            for chunk in frames.chunks(16) {
                let render = std::time::Instant::now();
                let batch: Vec<_> = chunk.par_iter().map(|fr| render_studio(scene, fr, &opts)).collect();
                anim_stats.render_cpu_ms += render.elapsed().as_secs_f64() * 1e3;
                anim_stats.frames_rendered += batch.len();
                anim_stats.cpu_frames += batch.len();
                let write = std::time::Instant::now();
                for img in batch {
                    if let Err(e) = stdin.write_all(&img.rgba) {
                        res = Err(format!("Failed writing frame to ffmpeg stdin: {}", e));
                        break;
                    }
                }
                anim_stats.write_ms += write.elapsed().as_secs_f64() * 1e3;
                if res.is_err() {
                    break;
                }
            }
            res
        }
        #[cfg(target_os = "macos")]
        VideoMode::PathTrace { samples, .. } if temporal => crate::pathtracer::video_temporal::render(
            scene,
            frames,
            &crate::PathTraceOptions {
                width,
                height,
                samples,
                device,
                view,
                exposure,
                ..Default::default()
            },
            &mut stdin,
            &mut anim_stats,
        ),
        VideoMode::PathTrace { samples, denoise } if stills => {
            let opts = crate::PathTraceOptions {
                width,
                height,
                samples,
                denoise,
                device,
                view,
                exposure,
                ..Default::default()
            };
            render_stills(scene, frames, &opts, &mut stdin, &mut anim_stats)
        }
        #[cfg(target_os = "macos")]
        VideoMode::PathTrace { samples, .. } if transport.is_some() => {
            crate::metal_post::transport::render_with_display(
                scene,
                frames,
                [width, height],
                samples,
                transport.as_deref().unwrap(),
                shot_display,
                &mut stdin,
                &mut anim_stats,
            )
        }
        #[cfg(target_os = "macos")]
        VideoMode::PathTrace { samples, .. } if shot.is_some() => {
            let plan = shot.expect("checked shot plan");
            plan.render(scene, frames, samples.max(1), shot_display, &mut stdin, &mut anim_stats)
        }
        VideoMode::PathTrace { samples, denoise } => {
            let shutter = vopts.shutter.clamp(0.0, 1.0) as f64;
            let m_steps = vopts.motion_steps.clamp(1, 16) as usize;
            let pipeline = neoblender_ir::envvar::var("ANIM_PIPELINE").map_or(true, |s| s != "0");
            let mode = neoblender_ir::envvar::var("ANIM_GPU_PIPELINE").unwrap_or_else(|_| "auto".into());
            let readback_batch = matches!(mode.as_str(), "1" | "batch" | "overlap");
            #[cfg(target_os = "macos")]
            let has_static_run = frames
                .windows(5)
                .any(|w| w.windows(2).all(|p| same_radiance_state(&p[0], &p[1])));
            #[cfg(not(target_os = "macos"))]
            let has_static_run = false;
            let pixels = u64::from(width) * u64::from(height);
            let allow_zero_copy =
                pipeline && !readback_batch && shutter <= 1e-4 && !has_static_run && pixels <= 1_048_576;
            let fused_batch = cfg!(target_os = "macos")
                && allow_zero_copy
                && (mode == "fused"
                    || (mode == "auto"
                        && denoise
                        && samples >= 8
                        && frames.len() >= crate::schedule::MIN_FRAMES
                        && pixels >= 65_536
                        && neoblender_ir::envvar::var("ANIM_GPU_POST").map_or(true, |v| v != "0")
                        && can_probe_geometry(scene, frames)));
            let gpu_pipeline = readback_batch || fused_batch;
            let mut renderer = AnimSequenceRenderer::new_for_video(
                scene,
                &frames[0],
                width,
                height,
                samples.max(1),
                denoise,
                vopts.temporal_stability,
                pipeline && gpu_pipeline && frames.len() >= 2 && shutter <= 1e-4,
                allow_zero_copy,
                device,
            )
            .with_display(view, exposure)
            .with_sample_reuse(sampling.reuse(neoblender_ir::envvar::var("ANIM_TEMPORAL_REUSE").ok().as_deref()));
            // Display history stays ordered on one post queue (or the CPU consumer). Two scene
            // slots can have GPU commands outstanding; the event-dependent NN
            // queue reads only an owned accumulation lease. The bounded channel
            // limits pending frames and prevents unbounded GPU allocations.
            let tune = mode == "auto" && fused_batch && renderer.stats.gpu_pipeline_slots == 2;
            let mut schedule = tune.then(|| crate::schedule::Scheduler::new(frames.len()));
            let mut post = pipeline.then(|| renderer.take_postprocess());
            let look = scene.environment.look;
            let res = std::thread::scope(|scope| {
                let queue_capacity = if gpu_pipeline {
                    crate::schedule::PIPE_CAPACITY
                } else {
                    2
                };
                let (tx, rx) = std::sync::mpsc::sync_channel::<PendingAnimFrame>(queue_capacity);
                // The bounded frame pipe also bounds unread timing messages.
                // Never wait for a probe or an encoder acknowledgement.
                let (feedback, completed) = std::sync::mpsc::channel::<(usize, f64)>();
                let stdin = &mut stdin;
                let writer = scope.spawn(move || -> Result<(f64, f64, f64), String> {
                    let mut write_ms = 0.0;
                    let mut previous = std::time::Instant::now();
                    let mut presented = |i| {
                        if tune {
                            let now = std::time::Instant::now();
                            let _ = feedback.send((i, (now - previous).as_secs_f64() * 1000.));
                            previous = now;
                        }
                    };
                    for (i, pending) in rx.into_iter().enumerate() {
                        #[cfg(target_os = "macos")]
                        if look.is_none() {
                            if let PendingAnimFrame::GpuRgba(mut frame) = pending {
                                write_ms += frame.write_rgba_to(stdin)?;
                                presented(i);
                                continue;
                            }
                        }
                        #[cfg(target_os = "macos")]
                        let pending = match pending {
                            PendingAnimFrame::GpuRgba(mut frame) => PendingAnimFrame::Ready(frame.finish_image()?),
                            other => other,
                        };
                        let mut img = match &mut post {
                            Some(post) => post.finish(pending)?,
                            None => match pending {
                                PendingAnimFrame::Ready(img) => img,
                                #[cfg(target_os = "macos")]
                                PendingAnimFrame::Gpu(..)
                                | PendingAnimFrame::GpuRgba(..)
                                | PendingAnimFrame::GpuCache { .. } => {
                                    unreachable!("synchronous renderer returns RGBA")
                                }
                                #[cfg(feature = "cuda")]
                                PendingAnimFrame::Cuda(..) => unreachable!("synchronous renderer returns RGBA"),
                            },
                        };
                        if let Some(look) = &look {
                            // Grain differs on every frame, as on film.
                            crate::look::apply_look(&mut img, look, i as u64);
                        }
                        let t = std::time::Instant::now();
                        stdin
                            .write_all(&img.rgba)
                            .map_err(|e| format!("Failed writing frame {i} to ffmpeg stdin: {e}"))?;
                        write_ms += t.elapsed().as_secs_f64() * 1e3;
                        presented(i);
                    }
                    let (temporal_ms, tone_ms) = post.as_ref().map_or((0.0, 0.0), |p| (p.temporal_ms, p.tone_ms));
                    Ok((write_ms, temporal_ms, tone_ms))
                });
                #[cfg(target_os = "macos")]
                let reuse = pipeline
                    && renderer.stats.used_gpu
                    && vopts.temporal_stability
                    && shutter <= 1e-4
                    && (width as usize) * (height as usize) <= 1_048_576
                    && neoblender_ir::envvar::var("ANIM_STATIC_REUSE").map_or(true, |v| v != "0");
                #[cfg(target_os = "macos")]
                let (mut run_start, mut run_end, mut cached_mask) = (0usize, 0usize, 0u8);
                for (i, fr) in frames.iter().enumerate() {
                    #[cfg(target_os = "macos")]
                    if reuse && i >= run_end {
                        run_start = i;
                        run_end = i + 1;
                        while run_end < frames.len() && same_radiance_state(fr, &frames[run_end]) {
                            run_end += 1;
                        }
                        cached_mask = 0;
                    }
                    #[cfg(target_os = "macos")]
                    let use_cache = reuse && run_end - run_start > 4;
                    #[cfg(target_os = "macos")]
                    if use_cache && cached_mask & (1u8 << (i & 3)) != 0 {
                        // The existing correlated seed sequence repeats every
                        // four frames. Same seed + exact same state = same
                        // Monte Carlo samples; preserve temporal processing.
                        renderer.stats.frames_rendered += 1;
                        renderer.stats.static_reuse_frames += 1;
                        if tx
                            .send(PendingAnimFrame::GpuCache {
                                epoch: run_start,
                                phase: i & 3,
                                source: None,
                            })
                            .is_err()
                        {
                            break;
                        }
                        continue;
                    }
                    let next_fr = frames.get(i + 1);
                    let (cam_end_owned, subframes): (Option<EvaluatedFrame>, Vec<EvaluatedFrame>) = if shutter > 1e-4 {
                        if let Some(ev_fn) = eval_at {
                            let subs: Vec<EvaluatedFrame> = (0..m_steps)
                                .map(|m| ev_fn(fr.frame + shutter * (m as f64 / m_steps as f64)))
                                .collect();
                            let end_fr = ev_fn(fr.frame + shutter);
                            (Some(end_fr), subs)
                        } else {
                            (next_fr.cloned(), Vec::new())
                        }
                    } else {
                        (None, Vec::new())
                    };
                    if tune {
                        // Drain even after a mid-shot fallback. The writer can
                        // still send timings for frames already in flight.
                        for (frame, elapsed) in completed.try_iter() {
                            if let Some(scheduler) = &mut schedule {
                                scheduler.observe(frame, elapsed, i);
                            }
                        }
                        if let Some(scheduler) = &mut schedule {
                            renderer.set_interleaving(scheduler.submit());
                        }
                    }
                    let pending = if pipeline {
                        renderer.trace_frame(scene, fr, cam_end_owned.as_ref(), &subframes, i)
                    } else {
                        PendingAnimFrame::Ready(renderer.render_frame(scene, fr, cam_end_owned.as_ref(), &subframes, i))
                    };
                    if tune && (renderer.stats.cpu_frames > 0 || renderer.stats.single_frame_gpu_frames > 0) {
                        // The incremental Metal session cannot resume. Discard
                        // partial counts so fallback frames never look dual.
                        schedule = None;
                    }
                    #[cfg(target_os = "macos")]
                    let pending = if use_cache {
                        match pending {
                            PendingAnimFrame::Gpu(frame, cam) => {
                                cached_mask |= 1u8 << (i & 3);
                                PendingAnimFrame::GpuCache {
                                    epoch: run_start,
                                    phase: i & 3,
                                    source: Some((frame, cam)),
                                }
                            }
                            p => p,
                        }
                    } else {
                        pending
                    };
                    if tx.send(pending).is_err() {
                        break;
                    }
                }
                drop(tx);
                writer.join().map_err(|_| "video writer thread panicked".to_string())?
            });
            renderer.sync_gpu_stats();
            renderer.stats.schedule = schedule.map(|s| s.stats);
            anim_stats = renderer.stats;
            if let Ok((write_ms, temporal_ms, tone_ms)) = &res {
                anim_stats.write_ms = *write_ms;
                if pipeline {
                    anim_stats.temporal_ms = *temporal_ms;
                    anim_stats.tone_ms = *tone_ms;
                }
            }
            if neoblender_ir::envvar::var_os("DEBUG").is_some() {
                let total_possible = anim_stats.frames_rendered * anim_stats.total_tris.max(1);
                let pct = 100.0 * anim_stats.total_moved_tris as f64 / total_possible.max(1) as f64;
                eprintln!(
                    "hb: anim seq  frames={} gpu={} moved_tris={}/{} ({:.1}%) geometry={:.1}ms slot-wait={:.1}ms deferred-wait={:.1}ms trace-call={:.1}ms CPU-render={:.1}ms",
                    anim_stats.frames_rendered,
                    anim_stats.used_gpu,
                    anim_stats.total_moved_tris,
                    total_possible,
                    pct,
                    anim_stats.geometry_update_ms(),
                    anim_stats.slot_wait_ms,
                    anim_stats.deferred_wait_ms,
                    anim_stats.trace_ms,
                    anim_stats.render_cpu_ms
                );
                eprintln!(
                    "hb: anim GPU pipeline slots={} static-reuse frames={} trace/NN command-window overlap={:.2}ms (not hardware occupancy)",
                    anim_stats.gpu_pipeline_slots, anim_stats.static_reuse_frames, anim_stats.nn_overlap_window_ms
                );
                eprintln!(
                    "hb: anim stages GPU AS build={:.2}ms ({}) refit={:.2}ms ({}) trace={:.2}ms denoise/post={:.2}ms; host readback={:.2}ms CPU temporal={:.2}ms post-call={:.2}ms ffmpeg pipe={:.2}ms (stages may overlap)",
                    anim_stats.build_gpu_ms, anim_stats.builds, anim_stats.refit_gpu_ms, anim_stats.refits,
                    anim_stats.trace_gpu_ms, anim_stats.denoise_gpu_ms, anim_stats.readback_cpu_ms,
                    anim_stats.temporal_ms, anim_stats.tone_ms, anim_stats.write_ms
                );
            }
            res.map(|_| ())
        }
    };

    // Close stdin so ffmpeg flushes and exits
    let encode_flush_start = std::time::Instant::now();
    drop(stdin);

    let output = child
        .wait_with_output()
        .map_err(|e| format!("Failed waiting for ffmpeg process: {}", e))?;
    anim_stats.encoder_flush_ms = encode_flush_start.elapsed().as_secs_f64() * 1e3;
    if neoblender_ir::envvar::var_os("DEBUG").is_some() {
        eprintln!("hb: ffmpeg flush  {:7.2} ms", anim_stats.encoder_flush_ms);
    }

    write_res?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!(
            "ffmpeg exited with status {}: {}",
            output.status,
            stderr.trim()
        ));
    }

    Ok(anim_stats)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_samples_are_independent_of_display_stabilization() {
        assert!(!VideoSampling::Full.reuse(None));
        assert!(VideoSampling::Preview.reuse(None));
        for mode in [VideoSampling::Full, VideoSampling::Preview] {
            assert!(!mode.reuse(Some("0")));
            assert!(mode.reuse(Some("1")));
            assert!(!mode.reuse(Some("invalid")));
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn repeating_a_frame_requires_identical_geometry_and_camera() {
        let mut from = EvaluatedFrame::default();
        from.frame = 179.;
        let mut to = from.clone();
        to.frame = 180.;
        assert!(same_radiance_state(&from, &to));
        to.camera_pos[0] += 1e-9;
        assert!(!same_radiance_state(&from, &to));
        to.camera_pos = from.camera_pos;
        to.object_aabb.insert("emitter".into(), to.scene_aabb);
        assert!(!same_radiance_state(&from, &to));
    }

    #[test]
    fn only_filters_requiring_linear_guides_leave_the_fast_animation_queue() {
        use crate::pathtracer::explicit_video_filter;
        for value in ["Quality", "oidn", "ATROUS", "a-trous", "Guided"] {
            assert!(explicit_video_filter(Some(value)));
        }
        for value in [None, Some("metal-nn"), Some("default"), Some("0"), Some("off")] {
            assert!(!explicit_video_filter(value));
        }
    }

    #[test]
    fn still_sequence_writes_the_displayed_bytes_once() {
        let scene = neoblender_ir::Scene::default();
        let frame = EvaluatedFrame::default();
        let opts = crate::PathTraceOptions {
            width: 12,
            height: 10,
            samples: 1,
            denoise: false,
            device: RenderDevice::Cpu,
            ..Default::default()
        };
        let (img, _) = crate::render_pathtrace_with_stats(&scene, &frame, &opts);
        let mut stats = AnimRenderStats::default();
        let mut buf = Vec::new();
        render_stills(&scene, &[frame.clone(), frame], &opts, &mut buf, &mut stats).unwrap();
        assert_eq!(buf, img.rgba.repeat(2));
        assert_eq!(stats.frames_rendered, 2);
        assert_eq!(stats.cpu_frames, 2);
    }

    #[test]
    fn lookahead_is_bounded_only_for_pathtraced_movies() {
        let path = VideoMode::PathTrace {
            samples: 24,
            denoise: true,
        };
        assert_eq!(pathtrace_lookahead(VideoMode::Studio, 96), None);
        assert_eq!(pathtrace_lookahead(path, 8), None);
        assert_eq!(pathtrace_lookahead(path, 9), Some(8));
        assert_eq!(pathtrace_lookahead(path, 32), Some(8));
        assert_eq!(pathtrace_lookahead(path, 33), Some(9));
        assert_eq!(pathtrace_lookahead(path, 192), Some(16));
    }
}
