use crate::pathtracer::{AnimRenderStats, AnimSequenceRenderer, PendingAnimFrame};
use crate::studio::{render_studio, StudioOptions, StudioView};
use neoblender_ir::{EvaluatedFrame, Scene};
use rayon::prelude::*;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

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
                let batch: Vec<_> = chunk.par_iter().map(|fr| render_studio(scene, fr, &opts)).collect();
                for img in batch {
                    if let Err(e) = stdin.write_all(&img.rgba) {
                        res = Err(format!("Failed writing frame to ffmpeg stdin: {}", e));
                        break;
                    }
                }
                if res.is_err() {
                    break;
                }
            }
            res
        }
        VideoMode::PathTrace { samples, denoise } => {
            let mut renderer = AnimSequenceRenderer::new(
                scene,
                &frames[0],
                width,
                height,
                samples.max(1),
                denoise,
                vopts.temporal_stability,
            );
            let shutter = vopts.shutter.clamp(0.0, 1.0) as f64;
            let m_steps = vopts.motion_steps.clamp(1, 16) as usize;
            // Ordered history is held by the writer. Trace and NN complete before the owned frame
            // crosses threads; CPU reprojection, view conversion and ffmpeg can overlap the next GPU trace.
            // The bounded queue also limits retained HDR/AOV frame memory.
            let pipeline = neoblender_ir::envvar::var("ANIM_PIPELINE").map_or(true, |s| s != "0");
            let mut post = pipeline.then(|| renderer.take_postprocess());
            let res = std::thread::scope(|scope| {
                let (tx, rx) = std::sync::mpsc::sync_channel::<PendingAnimFrame>(2);
                let stdin = &mut stdin;
                let writer = scope.spawn(move || -> Result<(f64, f64, f64), String> {
                    let mut write_ms = 0.0;
                    for (i, pending) in rx.into_iter().enumerate() {
                        let img = match &mut post {
                            Some(post) => post.finish(pending),
                            None => match pending {
                                PendingAnimFrame::Ready(img) => img,
                                #[cfg(target_os = "macos")]
                                PendingAnimFrame::Gpu(..) => unreachable!("synchronous renderer returns RGBA"),
                            },
                        };
                        let t = std::time::Instant::now();
                        stdin
                            .write_all(&img.rgba)
                            .map_err(|e| format!("Failed writing frame {i} to ffmpeg stdin: {e}"))?;
                        write_ms += t.elapsed().as_secs_f64() * 1e3;
                    }
                    let (temporal_ms, tone_ms) = post.as_ref().map_or((0.0, 0.0), |p| (p.temporal_ms, p.tone_ms));
                    Ok((write_ms, temporal_ms, tone_ms))
                });
                for (i, fr) in frames.iter().enumerate() {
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
                    let pending = if pipeline {
                        renderer.trace_frame(scene, fr, cam_end_owned.as_ref(), &subframes, i)
                    } else {
                        PendingAnimFrame::Ready(renderer.render_frame(scene, fr, cam_end_owned.as_ref(), &subframes, i))
                    };
                    if tx.send(pending).is_err() {
                        break;
                    }
                }
                drop(tx);
                writer.join().map_err(|_| "video writer thread panicked".to_string())?
            });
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
                    "hb: anim seq  frames={} gpu={} moved_tris={}/{} ({:.1}%) update={:.1}ms trace={:.1}ms temporal={:.1}ms",
                    anim_stats.frames_rendered,
                    anim_stats.used_gpu,
                    anim_stats.total_moved_tris,
                    total_possible,
                    pct,
                    anim_stats.update_ms,
                    anim_stats.trace_ms,
                    anim_stats.temporal_ms
                );
                eprintln!(
                    "hb: anim stages GPU AS build={:.2}ms ({}) refit={:.2}ms ({}) trace={:.2}ms denoise={:.2}ms; CPU readback={:.2}ms temporal={:.2}ms tone={:.2}ms ffmpeg pipe={:.2}ms",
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
