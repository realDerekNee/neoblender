"""Phone master F000..180. A single failing F090 is sufficient to reject a configuration.
The optional full check needs independent raw 256 spp Cycles images at all 181 times.
"""

import csv
import json
import math
import os
import subprocess as sp
import sys
sys.path.append("bench/integrated")
from pathlib import Path

import numpy as np
from locked import REPORT, ROOT, locked
from PIL import Image
from scene_profile import from_file, flag, require_effective
from stills import BLENDER, digest

src = REPORT / "integrated/r12/v13"
out = REPORT / "integrated" / sys.argv[1] / "film"
out.mkdir(exist_ok=True, parents=True)
cli = ROOT / "target/intbin12/neoblender"
control = out / "still64.mp4"
# Use frame 90 of this round's common raw sequence for both deliveries.
reference = out / "r256/090.png"


def rgb(p):
    a = np.asarray(Image.open(p).convert("RGB"), np.float32)
    assert a.shape == (1080, 1920, 3)
    return a


def psnr(a, b):
    return -10 * math.log10(max(1e-16, float(((a - b) ** 2).mean(dtype=np.float64)) / 255**2))


def movie():
    dest = out / "temporal.mp4"
    assert not dest.exists() and not (out/"temporal.log").exists()
    env = dict(
        os.environ,
        NEOBLENDER_DAEMON="0",
        NB_RENDER_CORE="1",
        NB_PHYSICS_REFERENCE="0",
        NB_SCENE_TRANSPORT=flag(from_file(src, "film")),
        NB_WAVEFRONT="1",
        NB_VIDEO_DENOISE="temporal",
        NB_VIDEO_RGB="1",
    )
    args = [
        cli,
        "eval",
        src / "film.nb",
        "--width",
        "1920",
        "--height",
        "1080",
        "--samples",
        "64",
        "--mp4-pathtrace",
        "--mp4",
        dest,
        "--json",
    ]
    job = locked(args, capture_output=True, text=True, env=env)
    (out / "temporal.log").write_text(job.stderr)
    job.check_returncode()
    (out / "cli.json").write_text(job.stdout)
    row = json.loads(job.stdout)
    d = row["artifacts"][0]["details"]
    assert d["gpu"] and d["cpu_frames"] == d["single_frame_gpu_frames"] == 0
    assert d["frames"] == 181 and d["requested_spp"] == 64 and d["ms"] > 0
    assert d["temporal_keys"] + d["temporal_interiors"] + d["static_reuse_frames"] == 181
    row["head"]=(out.parent/"revision.txt").read_text().strip()
    row["source_sha256"]=digest(src/"film.nb")
    row["binary_sha256"] = digest(cli)
    row["movie_sha256"] = digest(dest)
    require_effective(job.stderr, from_file(src, "film"))
    row["NB_SCENE_TRANSPORT"] = env["NB_SCENE_TRANSPORT"]
    row["NB_PHYSICS_REFERENCE"] = 0
    (out / "temporal.json").write_text(json.dumps(row, indent=2))
    print(d["ms"], flush=True)


def decode(movie, frame):
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-threads",
        "2",
        "-i",
        movie,
        "-vf",
        f"select=eq(n\\,{frame})",
        "-frames:v",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    return np.frombuffer(sp.check_output(cmd), np.uint8).reshape(1080, 1920, 3).astype(np.float32)


def mid():
    ref = rgb(reference)
    # Freeze the quality target before switching to a common reference. Also
    # evaluate each engine against a remeasured still as a diagnostic.
    with (REPORT / "video-denoise/quality.csv").open() as fp:
        target = float(
            next(
                r["psnr"]
                for r in csv.DictReader(fp)
                if r["scene"] == "phone" and r["frame"] == "90" and r["mode"] == "still"
            )
        )
    resident = psnr(decode(control, 90), ref) if control.exists() else psnr(rgb(out / "still090.png"),ref)
    data = {
        "gate": target,
        "resident": resident,
        "ref_spp": 256,
        "ref_sha256": digest(reference),
    }
    if (out / "temporal.json").exists():
        d = json.loads((out / "temporal.json").read_text())
        assert d["movie_sha256"] == digest(out / "temporal.mp4")
        score = psnr(decode(out / "temporal.mp4", 90), ref)
        data.update(
            temporal=score, delta=score - target, mid_ok=score >= target, delta_resident=score - resident
        )
    for s in (32, 48, 64, 96, 128):
        p = out / f"{s}/090.png"
        if p.exists():
            data[f"cycles{s}"] = psnr(rgb(p), ref)
    print(data)
    (out / "mid.json").write_text(json.dumps(data, indent=2))


def cycles(spp, frames):
    # One persistent Blender per complete timing, or short untimed batches for the raw reference.
    seq = ",".join(map(str, frames))
    args = [
        BLENDER,
        "-b",
        "--factory-startup",
        "-Y",
        src / "film.blend",
        "--python-exit-code",
        "1",
        "-P",
        ".integrate/film12/cycles.py",
        "--",
        out,
        seq,
        str(spp),
    ]
    job = locked(args, capture_output=True, text=True)
    (out / f"{spp}-{frames[0]:03d}.log").write_text(job.stdout + job.stderr)
    job.check_returncode()
    rows = [json.loads(x[11:]) for x in job.stdout.splitlines() if x.startswith("CYCLESJSON ")]
    assert [r["frame"] for r in rows] == list(frames)
    assert all(r["device"] and r["seconds"] > 0 and Path(r["path"]).is_file() for r in rows)
    print(spp, frames[0], len(rows), sum(r["seconds"] for r in rows), flush=True)


def delivery(spp):
    cmd = [
        BLENDER,
        "-b",
        "--factory-startup",
        "-Y",
        src / "film.blend",
        "--python-exit-code",
        "1",
        "-P",
        "bench/integrated/film_control.py",
        "--",
        out,
        str(spp),
    ]
    job = locked(cmd, capture_output=True, text=True)
    (out / f"cycles{spp}.log").write_text(job.stdout + job.stderr)
    job.check_returncode()
    row = next(json.loads(x[9:]) for x in job.stdout.splitlines() if x.startswith("FILMJSON "))
    assert row["device"] and len(row["times"]) == 181 and min(row["times"]) > 0
    assert 0 < row["render"] <= row["seconds"] and row["spp"] == spp
    row["psnr90"] = psnr(rgb(out / f"cycles{spp}-090.png"), rgb(reference))
    row["movie_sha256"] = digest(row["movie"])
    (out / f"cycles{spp}.json").write_text(json.dumps(row, indent=2))
    print("Cycles", spp, row["seconds"], row["psnr90"])


def parity(folder):
    # Compare the lossless 64 spp still reference and delivery against the same raw frames.
    def frames(name):
        return sp.Popen(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-threads",
                "2",
                "-i",
                name,
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "pipe:1",
            ],
            stdout=sp.PIPE,
        )

    def read(p):
        return (
            np.frombuffer(p.stdout.read(1920 * 1080 * 3), np.uint8).reshape(1080, 1920, 3).astype(np.float32)
        )

    result = []
    with frames(control) as still, frames(out / "temporal.mp4") as video:
        for i in range(181):
            ref = rgb(out / f"r256/{i:03d}.png")
            t = psnr(read(still), ref)
            v = psnr(read(video), ref)
            c = psnr(rgb(out / f"{folder}/{i:03d}.png"), ref)
            result.append({"frame": i, "control": t, "neo": v, "cycles": c, "ok": (v >= t and c >= t)})
        assert not still.stdout.read(1) and not video.stdout.read(1)
        assert still.wait() == video.wait() == 0
    with (out / f"parity-{folder}.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=result[0].keys())
        w.writeheader()
        w.writerows(result)
    print(sum(r["ok"] for r in result), "/ 181")


if __name__ == "__main__":
    if sys.argv[2] == "movie":
        movie()
    elif sys.argv[2] == "mid":
        mid()
    elif sys.argv[2] == "refs":
        for i in range(0, 181, 4):
            todo = [f for f in range(i, min(181, i + 4)) if not (out / f"r256/{f:03d}.png").exists()]
            if todo:
                cycles("r256", todo)
    elif sys.argv[2] == "delivery":
        delivery(int(sys.argv[3]))
    elif sys.argv[2] == "parity":
        parity(sys.argv[3])
    elif sys.argv[2] == "cycles":
        cycles(int(sys.argv[3]), range(181))
    else:
        raise SystemExit("expected movie, mid, refs, cycles SPP or parity SPP")
