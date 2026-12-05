use crate::pathtracer::{render_pathtrace, PathTraceOptions};
use crate::studio::{render_studio, StudioOptions, StudioView};
use hb_ir::{EvaluatedFrame, Scene};
use rayon::prelude::*;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

#[derive(Debug, Clone, Copy)]
pub enum VideoMode {
    Studio,
    PathTrace { samples: u32, denoise: bool },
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
                let batch: Vec<_> = chunk
                    .par_iter()
                    .map(|fr| render_studio(scene, fr, &opts))
                    .collect();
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
            // Each path-traced frame already saturates all CPU threads via rayon
            let mut res = Ok(());
            for (i, fr) in frames.iter().enumerate() {
                let opts = PathTraceOptions {
                    width,
                    height,
                    samples: samples.max(1),
                    max_bounces: 12,
                    denoise,
                    seed: 42u64.wrapping_add(i as u64 * 1009),
                    ..PathTraceOptions::default()
                };
                let img = render_pathtrace(scene, fr, &opts);
                if let Err(e) = stdin.write_all(&img.rgba) {
                    res = Err(format!("Failed writing frame {} to ffmpeg stdin: {}", i, e));
                    break;
                }
            }
            res
        }
    };

    // Close stdin so ffmpeg flushes and exits
    drop(stdin);

    let output = child
        .wait_with_output()
        .map_err(|e| format!("Failed waiting for ffmpeg process: {}", e))?;

    write_res?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!(
            "ffmpeg exited with status {}: {}",
            output.status,
            stderr.trim()
        ));
    }

    Ok(())
}
