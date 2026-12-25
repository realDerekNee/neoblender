//! FFmpeg transport shared by prepared frames and streaming studio clips.
use super::{pathtrace_lookahead, AnimRenderStats, Scene, VideoMode};
use std::io::Read;
use std::path::Path;
use std::process::{Child, ChildStdin, Command, Stdio};

fn find_ffmpeg() -> &'static str {
    if Path::new("/opt/homebrew/bin/ffmpeg").exists() {
        "/opt/homebrew/bin/ffmpeg"
    } else if Path::new("/usr/local/bin/ffmpeg").exists() {
        "/usr/local/bin/ffmpeg"
    } else {
        "ffmpeg"
    }
}

pub(super) fn destination(width: u32, height: u32, out_path: &Path) -> Result<bool, String> {
    if width == 0 || height == 0 || u64::from(width) * u64::from(height) > u64::from(u32::MAX) / 4 {
        return Err(format!("Invalid video dimensions: {}x{}", width, height));
    }

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() && !parent.exists() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create output directory {:?}: {}", parent, e))?;
        }
    }

    let is_gif = out_path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.eq_ignore_ascii_case("gif"))
        .unwrap_or(false);

    Ok(is_gif)
}

pub(super) struct Encoder {
    child: Child,
    errors: std::thread::JoinHandle<Vec<u8>>,
}

impl Encoder {
    pub(super) fn start(
        scene: &Scene,
        size: (u32, u32),
        mode: VideoMode,
        n: usize,
        is_gif: bool,
        rgb: bool,
        out_path: &Path,
    ) -> Result<(Self, ChildStdin), String> {
        let (width, height) = size;
        let fps = if scene.timeline.fps.is_finite() && scene.timeline.fps > 0.0 {
            scene.timeline.fps.clamp(1.0, 120.0)
        } else {
            30.0
        };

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
            if let Some(depth) = pathtrace_lookahead(mode, n) {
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

        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| "Failed to open ffmpeg stdin pipe".to_string())?;

        // A full stderr pipe must never stall stdin, including on a long
        // failing export. Retain only the first 16 KiB of diagnostics.
        let mut stderr = child.stderr.take().expect("piped FFmpeg stderr");
        let errors = std::thread::Builder::new().name("nb-ffmpeg".into()).spawn(move || {
            let mut bytes = Vec::new();
            let _ = stderr.by_ref().take(16 * 1024).read_to_end(&mut bytes);
            let _ = std::io::copy(&mut stderr, &mut std::io::sink());
            bytes
        });
        match errors {
            Ok(errors) => Ok((Self { child, errors }, stdin)),
            Err(e) => {
                drop(stdin);
                let _ = child.wait();
                Err(format!("Failed to read ffmpeg diagnostics: {e}"))
            }
        }
    }

    pub(super) fn finish(
        mut self,
        stdin: ChildStdin,
        result: Result<(), String>,
        mut stats: AnimRenderStats,
    ) -> Result<AnimRenderStats, String> {
        let flush = std::time::Instant::now();
        drop(stdin);
        let status = self.child.wait();
        let errors = self.errors.join().unwrap_or_default();
        stats.encoder_flush_ms = flush.elapsed().as_secs_f64() * 1e3;
        if neoblender_ir::envvar::var_os("DEBUG").is_some() {
            eprintln!("hb: ffmpeg flush  {:7.2} ms", stats.encoder_flush_ms);
        }
        let status = status.map_err(|e| format!("Failed waiting for ffmpeg process: {e}"))?;
        if !status.success() {
            let stderr = String::from_utf8_lossy(&errors);
            let detail = result.err().map(|e| format!("{e}. ")).unwrap_or_default();
            return Err(format!("{detail}ffmpeg exited with status {status}: {}", stderr.trim()));
        }
        result?;
        Ok(stats)
    }
}
