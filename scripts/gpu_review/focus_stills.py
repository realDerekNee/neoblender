"""One-shot candidate focus pull and a separate, gated zero-shutter sampling check."""
import argparse
import os
from pathlib import Path
import re
import shutil

import numpy as np
from PIL import Image, ImageDraw

import adaptive72
import motion
from compare import check, data, digest, write
from lens72 import difference, Watch
from motion import W, H, N
from projects import CheckedQueue, check_space

SCENE = adaptive72.SOURCE
INPUT = "2f7b733fe7b52a30b324ff0db04148f2cb91431c9756404b71c57170e6527afd"
# Original adaptive/full ticket stopped on a 191.659 ms Metal submission.
STOPPED = "83577c1d7df695038c49ad3426b75bfde590589d406a5dcf2d6af14feb8c3fbe"
ROLES = ("cpu", "candidate")
FAULT = re.compile(r"NB_(?:OIDN|REVIEW)_LIMIT|kIOGPU|MTLCommandBufferError|device lost|GPU (?:failed|error|hang)|"
                   r"out of GPU memory|hardware exception|InnocentVictim|ImpactingInteractivity", re.I)


def worker(root):
    side = root if root.name == "candidate" else root / "candidate"
    binary = side / "neoblender"
    check(binary.resolve() == binary and binary.is_file() and os.access(binary, os.X_OK),
          "need a regular executable candidate/neoblender")
    raw = binary.read_bytes()
    check(all(k in raw for k in (b"NB_REVIEW_GUARD_MS", b"NB_REVIEW_COMMANDS",
                                     b"NB_REVIEW_DEVICE", b"NB_REVIEW_LIMIT")), "missing CI command guard")
    sha = digest(binary)
    check(sha != STOPPED, "refusing to replay stopped focus build")
    manifest = side.parent / "SHA256SUMS"
    if manifest.is_file():
        entries = [line.split("  ", 1) for line in manifest.read_text().splitlines()]
        check([h for h, k in entries if k == "candidate/neoblender"] == [sha], "CI checksum mismatch")
    return binary, sha


def lease(out, label):
    path = out / "tickets" / label / "lease.json"
    row = data(path)
    check(path.resolve() == path and row["ticket"] == label and row["valid"] is True and row["device"] is False
          and not row["events"] and not row["competitors"] and row["device_streak"] == 0
          and row["limit_s"] == 570 and 0 < row["held"] < 570 and not row.get("watchdog")
          and not row.get("diagnostic_error") and not row.get("interrupted"), "incomplete or contested lease")
    native, decode = row["commands"]
    check(native["rc"] == decode["rc"] == 0 and row["take"] <= native["start"] < native["end"]
          <= decode["start"] < decode["end"] <= row["end"], "unexpected worker order")
    logs = []
    for cmd in (native, decode):
        check(cmd["flags"]["NB_REVIEW_GUARD_MS"] == "100" and cmd["flags"]["NB_BENCH_STOP_ON_RESET"] == "1"
              and cmd["flags"]["NB_VIDEO_RGB"] == "1", "safety or lossless setting changed")
        p = path.parent / cmd["log"]
        check(p.parent == path.parent and p.resolve() == p and row["files"][p.name] == digest(p), "changed log")
        logs.append(p.read_text(errors="replace"))
    check(not FAULT.search(logs[0]) and re.search(r"Video: h264[^\n]*\bgbrp\b", logs[1]),
          "fault or invalid RGB stream")
    return native, logs[0], digest(path)


def load_images(folder, hashes):
    names = [folder / f"{i:02d}.png" for i in range(N)]
    check(sorted(folder.glob("*.png")) == names and [digest(p) for p in names] == hashes, "frame set changed")
    frames = []
    for path in names:
        with Image.open(path) as img:
            check(path.resolve() == path and img.format == "PNG" and img.mode == "RGB"
                  and img.size == (W, H), "wrong focus PNG")
            frames.append(np.array(img))
    return np.stack(frames)


def captured_arm(out, role, binary, receipt):
    cpu = role == "cpu"
    video = out / role / "shot.mp4"
    cmd, log, sha = lease(out, SCENE.stem + "-" + role)
    check(cmd["argv"] == list(map(str, [binary, "eval", out / SCENE.name, "--mp4", video, "--mp4-pathtrace",
          "--json", "--device", "cpu" if cpu else "gpu", "-W", W, "-H", H, "-s", 64 if cpu else motion.SPP,
          "--shutter", "0.5", "--motion-steps", 8 if cpu else 2])), "unexpected camera or worker")
    check(cmd["flags"]["NB_ANIM_LOG_COUNTS"] == "1"
          and cmd["flags"]["NB_DENOISER"] == ("guided" if cpu else "metal-nn"), "wrong filter")
    proof = motion.verify(log, cpu)
    check(all(receipt[k] == v for k, v in proof.items()) and digest(video) == receipt["video_sha256"]
          and (not cpu or proof["commands"] == 0), "changed capture or GPU work in CPU control")
    return load_images(out / role, receipt["frame_sha256"]), sha


def prior(out, binary, sha):
    root = out.parent / "capture"
    report = data(root / "summary.json")
    check(root.resolve() == root and report["phase"] == "capture" and report["status"] == "captured"
          and report["worker_sha256"] == sha and report["input_sha256"] == INPUT == digest(root / SCENE.name)
          and set(report["clips"]) == set(ROLES), "need a valid half-shutter capture with this candidate")
    for role in ROLES:
        row = report["clips"][role]
        _, lease_sha = captured_arm(root, role, binary, row)
        check(row["lease_sha256"] == lease_sha and row["registry"] == report["registry"], "prior device or ticket changed")
    return report["registry"], digest(root / "summary.json")


def trailing(actual, reference):
    """Compare to this and the preceding control, without an overall tint offset."""
    current = reference[1:].astype(np.float64)
    previous = reference[:-1].astype(np.float64)
    step = previous - current
    error = actual[1:].astype(np.float64) - current
    # A diagnostic in the direction of a one-frame delay. At a static
    # patch there is no identifiable delay, even if the images differ.
    def remove_mean(x):
        return x - x.mean(axis=(1, 2), keepdims=True)

    diff, residual = remove_mean(step), remove_mean(error)
    signal = np.sum(diff**2, axis=(1, 2, 3))
    projected = np.sum(diff * residual, axis=(1, 2, 3))
    moving = np.abs(diff).max(axis=3) >= 4
    lag = moving & (np.sum((residual - diff)**2, axis=3) < np.sum(residual**2, axis=3))
    events = []
    for i, (num, den) in enumerate(zip(projected, signal)):
        eligible, closer = int(moving[i].sum()), int(lag[i].sum())
        events.append(dict(end=i+1, projection=float(num/den) if den > 0 else None,
                           eligible_pixels=eligible, closer_to_previous=closer,
                           previous_fraction=closer/eligible if eligible else None))
    return events, lag


def visual(out, ref_name, name, reference, actual):
    stats, residual = motion.metrics(actual, reference)
    stats["clips"] = {}
    for key, frames in ((ref_name, reference), (name, actual)):
        stats["clips"][key] = dict(contrast=motion.focus_edges(frames),
            adjacent=[difference(a, b) for a, b in zip(frames, frames[1:])])
    stats["lag"], lag = trailing(actual, reference)
    for label, x, y in (("near", 43, 48), ("far", 137, 63)):
        crop = np.s_[:, y:y+18, x:x+40]
        stats["lag_" + label], _ = trailing(actual[crop], reference[crop])
    stats["lag_note"] = ("Per-channel mean removed. Projection 0 matches current change, 1 matches a one-frame "
                         "delay. Pink shows pixels closer to the previous control where its change is >=4 levels "
                         "in any channel. Noise, different filters and sampling can cause false positives.")
    columns = [ref_name, name, ref_name + " change x4", name + " change x4", "Delta error x4", "Closer to previous"]
    sheet = Image.new("RGB", (32+len(columns)*(W+4), 32+N*(H+4)), "#18202a")
    draw = ImageDraw.Draw(sheet)
    for j, title in enumerate(columns):
        draw.text((32+j*(W+4), 8), title, fill="white")
    def changes(frames):
        return np.minimum(np.abs(np.diff(frames.astype(np.int16), axis=0))*4, 255).astype(np.uint8)
    marks = np.where(lag[..., None], np.array([255, 65, 135], dtype=np.uint8), np.uint8(0))
    for j, frames in enumerate((reference, actual, changes(reference), changes(actual), residual, marks)):
        if j >= 2:
            folder = out / ("change-" + ref_name, "change-" + name, "delta-error", "lag")[j-2]
            folder.mkdir()
        for i, frame in enumerate(frames, N-len(frames)):
            y = 32+i*(H+4)
            if not j:
                draw.text((5, y+H//2), str(i), fill="white")
            image = Image.fromarray(frame)
            sheet.paste(image, (32+j*(W+4), y))
            if j >= 2:
                image.save(folder / f"{i:02d}.png")
    sheet.save(out / "review.png")
    return stats


def capture(args, report):
    out = args.out
    queue = motion.studio_fifo(motion.STUDIO).Queue(out, minimum=motion.MINIMUM)
    frames = {}
    for role in ROLES:
        check(digest(args.worker) == report["worker_sha256"] and digest(out / SCENE.name) == INPUT,
              "worker or source changed")
        row = report["clips"][role] = motion.render(queue, out / SCENE.name, role, args.worker, out, args.ffmpeg)
        frames[role], row["lease_sha256"] = captured_arm(out, role, args.worker, row)
        check(report.setdefault("registry", row["registry"]) == row["registry"], "physical device changed")
        write(out / "summary.json", report)
    check_space(out)
    report["diagnostic_rgb8"] = visual(out, *ROLES, frames["cpu"], frames["candidate"])
    report["status"] = "captured"


def adaptive(args, report):
    out = args.out
    queue = CheckedQueue(motion.STUDIO, out)
    images = {}
    for role, threshold in (("full", "0"), ("adaptive", "0.01")):
        label = "focus-zero-" + role
        with queue.take(label) as ticket:
            ticket.memory = Watch(out, ticket, False)
            frames = adaptive72.shoot(args, report, ticket, role, threshold)
        row = report["rows"][role]
        _, _, row["lease_sha256"] = lease(out, label)
        if role == "full":
            check(row["verified_full_frames"] == N and row["details"]["uniform_spp"] == adaptive72.SPP
                  and row["details"]["full_spp_frames"] == N and row["count_plane"].get("early_pixels") == 0,
                  "full-budget control not verified")
        check_space(out)
        hashes = []
        for i, frame in enumerate(frames):
            path = out / role / f"{i:02d}.png"
            with path.open("xb") as stream:
                Image.fromarray(frame).save(stream, format="PNG")
            hashes.append(digest(path))
        row["frame_sha256"] = hashes
        images[role] = load_images(out / role, hashes)
        write(out / "summary.json", report)
    report["count_status"] = adaptive72.classify(report["rows"])
    report["diagnostic_rgb8"] = visual(out, "full", "adaptive", images["full"], images["adaptive"])
    report["status"] = "captured"


def run(args):
    check(args.artifacts.is_absolute() and args.batch.is_absolute(), "absolute paths required")
    args.batch = args.batch.resolve()
    args.scene = "focus"
    args.out = args.batch / args.scene / args.phase
    check(not args.out.is_relative_to(motion.STUDIO) and not args.out.parent.is_symlink(), "invalid output")
    check_space(args.batch if args.batch.exists() else args.batch.parent)
    args.worker, sha = worker(args.artifacts)
    args.ffmpeg = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
    check(Path(args.ffmpeg).is_file() and digest(SCENE) == INPUT, "missing FFmpeg or changed chart")
    report = dict(scene=args.scene, phase=args.phase, status="incomplete", worker_sha256=sha,
                  input_sha256=INPUT, clips={}, rows={}, manual_review=True)
    if args.phase == "adaptive":
        report["registry"], report["capture_sha256"] = prior(args.out, args.worker, sha)
        report["scope"] = ("Zero shutter, 16 spp, Metal NN. Only frame zero has a count dump. "
                           "Compare adaptive against a fresh full-budget GPU control, not the half-shutter CPU clip.")
    else:
        report["scope"] = ("Candidate only, shutter 0.5. Guided CPU 64 spp/8 steps is a reference, not noise-free "
                           "truth. Metal NN uses 8 spp/2 steps. No speed or automatic quality verdict.")
    args.out.mkdir(parents=True)
    try:
        shutil.copyfile(SCENE, args.out / SCENE.name)
        (adaptive if args.phase == "adaptive" else capture)(args, report)
    except BaseException as exc:
        report.update(status="stopped", error=f"{type(exc).__name__}: {exc}", retry=False)
        raise
    finally:
        write(args.out / "summary.json", report)
        if args.phase == "adaptive":
            write(args.out / "result.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("capture", "adaptive"), default="capture")
    parser.add_argument("--artifacts", required=True, type=Path)
    parser.add_argument("--batch", required=True, type=Path)
    args = parser.parse_args()
    result = run(args)
    print(args.phase, result["status"], result.get("count_status", ""), args.out / "review.png", flush=True)


if __name__ == "__main__":
    main()
