"""A guarded, zero-shutter 16 spp comparison for the PR 72 focus pull."""
import argparse
import os
from pathlib import Path
import re
import shutil

import numpy as np
from PIL import Image

from audit73 import cli_report
from compare import check, digest, write
from lens72 import Watch, difference, invoke
from motion import W, H, N, metrics
from projects import CheckedQueue, check_space
from verify_ci import CONTEXT


SPP = 16
SOURCE = Path(__file__).with_name("motion_focus.nb").resolve()


def count_evidence(folder):
    # The synchronous trace writes a/n/c once, guarded by !c.f32.exists().
    # No count from frame zero is extrapolated to the following seven frames.
    paths = [folder / (k + ".f32") for k in ("a", "n", "c")]
    evidence = dict(observed_frames=[], sha256={p.name: digest(p) for p in paths if p.is_file()})
    if not all(p.is_file() and p.stat().st_size == W*H*16 for p in paths):
        return dict(evidence, issue="missing or truncated first-frame dump")
    counts = np.fromfile(paths[0], dtype="<f4").reshape(H, W, 4)[:, :, 3]
    if not np.isin(counts, [4, 8, 12, 16]).all():
        return dict(evidence, issue="invalid count plane for four-sample dispatches")
    evidence.update(observed_frames=[0], pixels=int(counts.size),
                    early_pixels=int((counts < SPP).sum()), mean_spp=float(counts.mean()),
                    histogram={str(n): int((counts == n).sum()) for n in (4, 8, 12, 16)})
    return evidence


def movie_details(log):
    cli = cli_report(log)
    check(cli["ok"], "CLI failed")
    d, = [a["details"] for a in cli["artifacts"] if a["kind"] == "mp4"]
    check((d["width"], d["height"], d["frames"], d["frame_range"]) == (W, H, N, [0, N-1])
          and d["requested_spp"] == SPP and d.get("seed") is None, "unexpected video settings")
    check(d["gpu"] and d["gpu_pipeline_slots"] == 1 and d["cpu_frames"] == 0
          and d["static_reuse_frames"] == d["sample_reuse_frames"] == d["single_frame_gpu_frames"] == 0
          and d["denoiser"] == "metal-nn" and d["timing"]["trace_gpu_ms"] > 0
          and d["timing"]["denoise_post_gpu_ms"] > 0, "expected fresh incremental Metal frames with Metal NN")
    return d


def shoot(args, report, ticket, label, threshold):
    folder = args.out / label
    dump = folder / "linear"
    dump.mkdir(parents=True)
    video, rgb = folder / "focus.mp4", folder / "focus.rgb"
    flags = dict(NB_ANIM_ADAPTIVE=threshold, NB_ANIM_TEMPORAL_REUSE="0", NB_VIDEO_RGB="1",
                 NB_ANIM_PIPELINE="0", NB_ANIM_GPU_POST="0", NB_ANIM_SPP_STATS="1",
                 NB_ANIM_SHUTTER_DUMP=str(dump), NB_DENOISER="metal-nn")
    argv = [args.worker, "eval", args.out / SOURCE.name, "--device", "gpu", "--mp4-pathtrace",
            "--mp4", video, "--shutter", "0", "-W", W, "-H", H, "-s", SPP, "--json"]
    row = report["rows"][label] = dict(flags=flags)
    check(digest(args.out / SOURCE.name) == report["input_sha256"] and digest(args.worker) == report["worker_sha256"],
          "scene or worker changed")
    log, env = invoke(args, report, ticket, label, argv, folder, flags)
    row["details"] = movie_details(log)
    counts = re.findall(r"^nb: verified (\d+) pixels at (\d+) fresh spp$", log, re.M)
    row["verified_full_frames"] = sum((int(n), int(s)) == (W*H, SPP) for n, s in counts)
    row["count_plane"] = count_evidence(dump)
    decode = ticket.call("decode-" + label, [args.ffmpeg, "-nostdin", "-hide_banner", "-hwaccel", "none",
                         "-i", video, "-map", "0:v:0", "-fps_mode", "passthrough",
                         "-f", "rawvideo", "-pix_fmt", "rgb24", rgb], env)
    check(re.search(r"Video: h264[^\n]*\bgbrp\b", decode), "expected lossless RGB H.264")
    frames = np.fromfile(rgb, np.uint8).reshape(N, H, W, 3)
    row.update(video_sha256=digest(video), rgb_sha256=digest(rgb),
               adjacent_rgb8=[difference(a, b) for a, b in zip(frames, frames[1:])])
    write(args.out / "result.json", report)
    return frames


def classify(rows):
    full, adaptive = rows["full"], rows["adaptive"]
    if (full["count_plane"].get("early_pixels") != 0 or full["verified_full_frames"] != N
            or full["details"]["uniform_spp"] != SPP or full["details"]["full_spp_frames"] != N):
        return "full_budget_unverified"
    if "early_pixels" not in adaptive["count_plane"]:
        return "adaptive_counts_unavailable"
    if adaptive["verified_full_frames"] or adaptive["details"]["full_spp_frames"]:
        return "adaptive_dispatch_unverified"
    return "early_stop_observed_frame_0" if adaptive["count_plane"]["early_pixels"] else "no_early_stop_observed"


def run(args, report):
    args.worker = args.artifacts / "candidate/neoblender"
    raw = args.worker.read_bytes()
    check(os.access(args.worker, os.X_OK) and all(k in raw for k in (
        b"NB_REVIEW_GUARD_MS", b"NB_REVIEW_DEVICE", b"NB_REVIEW_COMMANDS", b"NB_REVIEW_LIMIT")),
        "guarded candidate required")
    del raw
    args.ffmpeg = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
    check(Path(args.ffmpeg).is_file(), "missing FFmpeg")
    shutil.copyfile(SOURCE, args.out / SOURCE.name)
    report.update(worker_sha256=digest(args.worker), input_sha256=digest(SOURCE))
    queue = CheckedQueue(CONTEXT, args.out)
    with queue.take("adaptive72") as ticket:
        ticket.memory = Watch(args.out, ticket, False)
        full = shoot(args, report, ticket, "full", "0")
        adaptive = shoot(args, report, ticket, "adaptive", "0.01")
    check_space(args.out)
    comparison, maps = metrics(adaptive, full)
    comparison["per_frame"] = [difference(a, b) for a, b in zip(adaptive, full)]
    for role, frames in (("full", full), ("adaptive", adaptive), ("delta_x4", maps)):
        target = args.out / role
        target.mkdir(exist_ok=True)
        for i, frame in enumerate(frames, int(role == "delta_x4")):
            Image.fromarray(frame).save(target / f"{i:02d}.png")
    report.update(status=classify(report["rows"]), comparison_rgb8=comparison,
                  scope="Count plane only for frame 0. Seven changes in displayed RGB vs full budget. "
                        "No claim of early stopping in frames 1 through 7.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("artifacts", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--scene", choices=("adaptive",), required=True)
    args = parser.parse_args()
    check(args.artifacts.is_absolute() and args.out.is_absolute(), "absolute paths required")
    check_space(args.out.parent)
    args.out.mkdir()
    args.out = args.out.resolve()
    report = dict(scene=args.scene, status="pending", rows={})
    try:
        run(args, report)
    except BaseException as e:
        report.update(status="stopped", error=f"{type(e).__name__}: {e}")
        raise
    finally:
        write(args.out / "result.json", report)
        print(report["status"], report.get("error", ""), report.get("comparison_rgb8", {}), flush=True)


if __name__ == "__main__":
    main()
