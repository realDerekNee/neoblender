"""Two short lens-motion checks. Only accepts CI workers with the Metal guard."""
import argparse
import json
import re
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from compare import check, clean_env, digest, studio_fifo, write


HERE = Path(__file__).resolve().parent
STUDIO = Path.home() / "Documents/.neoblender-context"
W, H, N, SPP = 224, 128, 8, 8
MINIMUM = 4_000_000_000
LIMIT = 100
ORDER = {"zoom": ("main", "candidate"), "focus": ("candidate", "main")}
FAILED = re.compile(r"NB_REVIEW_LIMIT|retrying|fallback|unavailable|falling back|"
                    r"animation frame \d+ failed|Metal [^\n]*failed|switching to individual frames", re.I)


class DiskFloor:
    """Ticket.call polls this hook while it owns the worker's process group."""

    def __init__(self, queue, folder):
        self.queue = queue
        self.folder = folder

    def attach(self, tag, pid):
        self.queue.check_space()
        self.log = self.folder / "native.log" if tag == "native" else None

    def wait(self, process, timeout):
        self.queue.check_space()
        end = time.monotonic() + min(.25, timeout)
        while True:
            if self.log:
                check(not FAILED.search(self.log.read_text(errors="replace")), "aborting failed animation")
            try:
                return process.wait(timeout=max(0, min(.02, end - time.monotonic())))
            except subprocess.TimeoutExpired:
                if time.monotonic() >= end:
                    raise


def verify(text, cpu):
    check(not FAILED.search(text), "worker warning or GPU error")
    devices = re.findall(r"^NB_REVIEW_DEVICE rt=(\d+) limit_ms=([\d.]+) name=(.+) registry=([1-9]\d*)$", text, re.M)
    commands = re.findall(r"^NB_REVIEW_COMMANDS count=(\d+) peak_ms=([\d.]+) submitted=(\d+)$", text, re.M)
    check(len(devices) == len(commands) == text.count("NB_REVIEW_DEVICE") == text.count("NB_REVIEW_COMMANDS") == 1,
          "missing or repeated Metal guard receipt")
    rt, limit, name, registry = devices[0]
    count, peak = int(commands[0][0]), float(commands[0][1])
    check(count == int(commands[0][2]), "submitted Metal commands did not all complete")
    check(rt == "1" and float(limit) == LIMIT and 0 <= peak < LIMIT, "invalid Metal guard receipt")
    rows = [json.loads(s) for s in text.splitlines() if s.startswith("{") and '"neoblender-cli-v1"' in s]
    check(len(rows) == 1 and rows[0]["ok"], "missing CLI report")
    films = [a for a in rows[0]["artifacts"] if a["kind"] == "mp4"]
    check(len(films) == 1, "expected one movie")
    d = films[0]["details"]
    check((d["width"], d["height"], d["frames"], d["frame_range"]) == (W, H, N, [0, N-1]),
          "unexpected clip dimensions or frame range")
    check(d["requested_spp"] == (64 if cpu else SPP) and d["static_reuse_frames"] == 0
          and d["single_frame_gpu_frames"] == 0 and d["sample_reuse_frames"] == 0,
          "sample budget, reuse or fallback mismatch")
    if cpu:
        check(not d["gpu"] and d["cpu_frames"] == N and d["denoiser"] == "guided",
              "expected a guided main CPU control")
    else:
        check(count >= N and peak > 0 and d["gpu"] and d["gpu_pipeline_slots"] > 0
              and d["cpu_frames"] == 0 and d["denoiser"] == "metal-nn"
              and d["timing"]["trace_gpu_ms"] > 0 and d["timing"]["denoise_post_gpu_ms"] > 0,
              "no proof of incremental Metal rendering and neural denoising")
        pixels = re.findall(r"^verified_shutter (\d+) (\d+)$", text, re.M)
        check(pixels == [(str(W*H), str(SPP))] * N, "missing or incomplete per-frame sample audit")
    return dict(device=name, registry=registry, rt=True, limit_ms=LIMIT, commands=count,
                submitted=int(commands[0][2]), peak_ms=peak,
                details=d, verified_shutter_frames=0 if cpu else N)


def render(queue, scene, role, worker, out, ffmpeg):
    cpu = role == "cpu"
    target = out / role
    target.mkdir()
    video = target / "shot.mp4"
    env = clean_env()
    env.update(HOME=str(target), TMPDIR=str(target), NB_CACHE_DIR=str(target / "cache"),
               NB_REVIEW_GUARD_MS=str(LIMIT), NB_BENCH_STOP_ON_RESET="1",
               NB_ANIM_LOG_COUNTS="1", NB_VIDEO_RGB="1", NB_DENOISER="guided" if cpu else "metal-nn")
    args = [worker, "eval", scene, "--mp4", video, "--mp4-pathtrace", "--json",
            "--device", "cpu" if cpu else "gpu", "-W", W, "-H", H, "-s", 64 if cpu else SPP,
            "--shutter", "0.5", "--motion-steps", 8 if cpu else 2]
    with queue.take(f"{scene.stem}-{role}") as t:
        check(t.memory is None, "unexpected memory monitor")
        t.memory = DiskFloor(queue, t.path)
        try:
            receipt = verify(t.call("native", args, env), cpu)
            queue.check_space()
            # CPU decode remains on this ticket so peers never see an unrelated FFmpeg.
            log = t.call("decode", [ffmpeg, "-nostdin", "-hide_banner", "-hwaccel", "none",
                                   "-i", video, "-map", "0:v:0", "-fps_mode", "passthrough",
                                   "-pix_fmt", "rgb24", "-start_number", "0", target / "%02d.png"], env)
            check(re.search(r"Video: h264[^\n]*\bgbrp\b", log), "expected lossless RGB H.264")
            queue.check_space()
        finally:
            t.memory = None
    frames = [target / f"{i:02d}.png" for i in range(N)]
    check(sorted(target.glob("*.png")) == frames, "wrong decoded frame count")
    receipt.update(video_sha256=digest(video), frame_sha256=[digest(p) for p in frames])
    return receipt


def metrics(image, cpu):
    # Promote the bytes before both subtractions. Compare the signed temporal changes.
    residual = image.astype(np.float32) - cpu.astype(np.float32)
    delta = np.diff(residual, axis=0)

    def rms(x):
        return np.sqrt(np.mean(x*x, dtype=np.float64, axis=(1, 2, 3)))

    change = rms(delta)
    return dict(frame_rmse=rms(residual).tolist(), temporal_rmse=change.tolist(),
                temporal_mae=np.abs(delta).mean(axis=(1, 2, 3)).tolist(),
                mean_temporal_rmse=float(change.mean()),
                worst_transition_end=int(change.argmax()) + 1), np.minimum(255, 4*np.abs(delta)).astype(np.uint8)


def focus_edges(frames):
    # Fixed patches inside the two sets of vertical bars in the locked-off shot.
    gray = frames.astype(np.float32) @ np.array([.2126, .7152, .0722], dtype=np.float32)
    return {key: np.abs(np.diff(gray[:, y:y+18, x:x+40], axis=2)).mean(axis=(1, 2)).tolist()
            for key, x, y in (("near", 43, 48), ("far", 137, 63))}


def review(out, scene):
    names = ("cpu", "main", "candidate")
    cols = ["Main CPU control", "Main Metal", "Candidate Metal",
            "Main |delta error| x4", "Candidate |delta error| x4"]
    sheet = Image.new("RGB", (32 + 5*(W+4), 32 + N*(H+4)), "#18202a")
    draw = ImageDraw.Draw(sheet)
    for j, name in enumerate(cols):
        draw.text((32+j*(W+4), 8), name, fill="white")
    results = {}
    for j, role in enumerate(names):
        frames = []
        for i in range(N):
            with Image.open(out / role / f"{i:02d}.png") as img:
                check(img.size == (W, H) and img.mode == "RGB", "unexpected PNG format")
                frames.append(np.array(img))
                y = 32+i*(H+4)
                sheet.paste(img, (32+j*(W+4), y))
                if j == 0:
                    draw.text((5, y+H//2), str(i), fill="white")
        raw = np.stack(frames)
        if scene == "focus":
            results.setdefault("bar_contrast", {})[role] = focus_edges(raw)
        if role == "cpu":
            cpu = raw
            continue
        results[role], maps = metrics(raw, cpu)
        for i, frame in enumerate(maps, 1):
            sheet.paste(Image.fromarray(frame), (32+(j+2)*(W+4), 32+i*(H+4)))
    sheet.save(out / "review.png")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--scene", required=True, choices=ORDER)
    args = parser.parse_args()
    check(args.artifacts.is_absolute(), "use absolute --artifacts")
    scene = HERE / f"motion_{args.scene}.nb"
    ffmpeg = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
    check(Path(ffmpeg).is_file(), "missing FFmpeg")
    workers = {brand: args.artifacts / brand / "neoblender" for brand in ORDER[args.scene]}
    for path in workers.values():
        # Fail closed before launching a CLI that might submit an unguarded command.
        binary = path.read_bytes()
        check(all(flag in binary for flag in (b"NB_REVIEW_GUARD_MS", b"NB_REVIEW_COMMANDS",
                                               b"NB_REVIEW_DEVICE", b"NB_REVIEW_LIMIT")), f"unguarded worker {path}")
        del binary
    check(shutil.disk_usage(args.out.parent).free >= MINIMUM, "less than 4 GB free")
    args.out.mkdir()
    out = args.out.resolve()
    report = dict(scene=args.scene, scene_sha256=digest(scene), status="pending",
                  binaries={r: digest(p) for r, p in workers.items()}, clips={})
    try:
        check(len(set(report["binaries"].values())) == 2, "duplicated workers")
        queue = studio_fifo(STUDIO).Queue(out, minimum=MINIMUM)
        shutil.copyfile(scene, out / scene.name)
        for role in ("cpu", *ORDER[args.scene]):
            worker = workers["main" if role == "cpu" else role]
            report["clips"][role] = render(queue, out / scene.name, role, worker, out, ffmpeg)
            write(out / "result.json", report)
        check(len({(row["device"], row["registry"]) for row in report["clips"].values()}) == 1, "devices differ")
        queue.check_space()
        report.update(residual_display_rgb8=review(out, args.scene), status="needs_manual_review")
    except BaseException as exc:
        report.update(status="stopped", error=str(exc))
        raise
    finally:
        write(out / "result.json", report)
    print(out / "review.png")
    print(json.dumps(report["residual_display_rgb8"], indent=2))


if __name__ == "__main__":
    main()
