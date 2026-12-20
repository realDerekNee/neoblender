"""Build the upstream temporal path in isolation. Add the common loader, an RGBA writer and post-fence counter reads."""

from pathlib import Path
import json
import hashlib
import sys
import subprocess as sp

root = Path(__file__).resolve().parents[3]
p = Path(__file__).resolve().parent
r = root / ".experiment/r13"
denoise = "94eed21d3fa4f769ed34f686711441825cce7f56"
loader = "d8952d880aff87fb0e307307a62fdd4695106a0f"
src = r / "denoise-src"
exe = r / "temporal"


def build():
    src.mkdir(parents=True, exist_ok=True)
    with sp.Popen(
        [
            "git",
            "archive",
            denoise,
            "Cargo.lock",
            "Cargo.toml",
            "crates",
            "grammar",
            "profiles",
            "neoblender_bridge",
            "SKILL.md",
            "interop/three",
        ],
        cwd=root,
        stdout=sp.PIPE,
    ) as files:
        sp.run(["tar", "-x", "-C", src], stdin=files.stdout, check=True)
    assert files.returncode == 0
    # These hooks read n_done directly. Both observations and compact repairs
    # have completed by the time their respective hook runs. Reject a path that
    # already mixed historical weights before this read.
    core = src / "crates/neoblender-render/src"
    pt = core / "metal_pt.rs"
    code = pt.read_text()
    for anchor, hook in [
        (
            "            if let Some(pass) = repair {\n                pass.finish(&acc_c);",
            "            temporal::completed_paths(&acc_a,w,h,repair.as_ref(),false,total_spp)?;",
        ),
        (
            "        let denoised_opt = if denoise && !separate_filter && w >= 4 && h >= 4 {",
            """        if history_on || repair.as_ref().is_some_and(|x|x.gather.is_some()) {
            return Err("would count mixed history".into());
        }
        temporal::completed_paths(&acc_a,w,h,repair.as_ref(),true,total_spp)?;""",
        ),
    ]:
        assert code.count(anchor) == 1
        code = code.replace(anchor, hook + "\n" + anchor)
    pt.write_text(code)
    with (core / "metal_temporal.rs").open("a") as f:
        f.write("\n" + (p / "meter.rs").read_text())
    # Same scene, frame indices, camera interpolation as BOTH R12 arms.
    file = "crates/neoblender-cli/examples/film.rs"
    film = sp.check_output(["git", "show", loader + ":" + file], cwd=root, text=True)
    film = film.split('    #[cfg(target_os = "macos")]\n    if args[5] == "coverage"')[0]
    assert film.endswith("        .collect();\n")
    film = film.replace(
        "use neoblender_render::{render_video_mp4_on_device, AnimSequenceRenderer, RenderDevice, VideoMode, VideoOptions};",
        "use neoblender_render::{RenderDevice, AnimRenderStats, PathTraceOptions};",
    )
    film = film.replace("    io::Write,\n", "").replace("    process::{Command, Stdio},\n", "")
    film += r"""
    let load = start.elapsed().as_secs_f64();
    let mut dest = std::fs::File::create_new(out).unwrap();
    let mut stats = AnimRenderStats::default();
    assert_eq!(args[5], "temporal");
    assert!(spp >= 8);
    let opt = PathTraceOptions { width:w, height:h, samples:spp, device:RenderDevice::Gpu,
                                 denoise:true, view:neoblender_render::ViewTransform::AgX, exposure:0.,
                                 ..Default::default() };
    neoblender_render::video::temporal_rgba(&s, &frames, &opt, &mut dest, &mut stats).unwrap();
    assert!(stats.used_gpu && stats.frames_rendered == count && stats.cpu_frames == 0);
    assert!(stats.temporal_keys > 0 && stats.temporal_observation_paths > 0,
            "unavailable temporal path; never count a fallback as temporal");
    println!("{}",serde_json::json!({
        "frames":stats.frames_rendered,"spp":spp,"triangles":stats.total_tris,
        "trace_ms":stats.trace_gpu_ms,"post_ms":stats.denoise_gpu_ms,
        "load_s":load,"total_s":start.elapsed().as_secs_f64(),
        "keys":stats.temporal_keys,"motion":stats.temporal_motion_frames,
        "interiors":stats.temporal_interiors,"filter":stats.denoiser,
        "observed":stats.temporal_observation_paths,"guide":stats.temporal_guide_paths,
        "repairs":stats.temporal_repair_paths,"history":stats.temporal_history_pixels,
        "min_history":stats.temporal_min_history_pixels,
        "prefix":stats.temporal_base_spp,"detail":stats.temporal_detail_spp,
        "repair_budget":stats.temporal_repair_spp
    }));
}
"""
    adapter = src / file
    adapter.parent.mkdir(exist_ok=True)
    adapter.write_text(film)
    with (src / "crates/neoblender-render/src/video.rs").open("a") as f:
        f.write(r"""
#[cfg(target_os = "macos")]
pub fn temporal_rgba(scene: &Scene, frames: &[EvaluatedFrame], opt:&crate::PathTraceOptions,
                     sink:&mut dyn Write, stats:&mut AnimRenderStats) -> Result<(), String> {
    crate::pathtracer::video_temporal::render(scene, frames, opt, sink, stats)
}
""")


if __name__ == "__main__":
    if "--resume" not in sys.argv:
        build()
    sp.run(
        [
            "cargo",
            "build",
            "--offline",
            "--locked",
            "--release",
            "-p",
            "neoblender-cli",
            "--example",
            "film",
            "--jobs",
            "5",
        ],
        cwd=src,
        check=True,
    )
    exe.write_bytes((src / "target/release/examples/film").read_bytes())
    exe.chmod(0o755)
    (p / "denoise-build.json").write_text(
        json.dumps(dict(denoise=denoise, loader=loader, exe=hashlib.sha256(exe.read_bytes()).hexdigest()))
        + "\n"
    )
