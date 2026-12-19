"""Measure decoded films, with independent image metrics only where truth exists."""

import csv
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from series import holdout, pairs, tmp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench import luma, ssim

out = Path(__file__).resolve().parent
W, H, N = 1920, 1080, 240


def source(scene, key):
    return tmp / f"{scene}-{key}.mp4"


def stream(scene, key):
    src = source(scene, key)
    probe = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v",
                "-show_entries",
                "stream=width,height,nb_frames,duration,avg_frame_rate",
                "-of",
                "json",
                src,
            ]
        )
    )["streams"][0]
    assert [probe["width"], probe["height"], int(probe["nb_frames"])] == [W, H, N]
    assert float(probe["duration"]) == 10 and probe["avg_frame_rate"] == "24/1", probe
    with subprocess.Popen(
        ["ffmpeg", "-v", "error", "-threads", "2", "-i", src, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        stdout=subprocess.PIPE,
    ) as p:
        for _ in range(N):
            b = p.stdout.read(W * H * 3)
            assert len(b) == W * H * 3
            yield np.frombuffer(b, dtype="uint8").reshape(H, W, 3)
        assert not p.stdout.read(1) and p.wait() == 0


def contact(i):
    """Project the actual contact point onto the 48 mm camera in motion.nb."""
    t = i / (N - 1)
    a = 2 * math.pi * t
    p = np.array([-1.06 * math.cos(a), -0.06 + 0.2 * math.sin(a), 0.0])
    eye = np.array([0.0, -4.9, 1.26]) + (t - 0.5) * np.array([0.74, 0.26, -0.12])

    def unit(v):
        return v / np.linalg.norm(v)

    fwd = unit(np.array([0, 0.48, 0.45]) - eye)
    right = unit(np.cross(fwd, [0, 0, 1]))
    up = np.cross(right, fwd)
    u = p - eye
    factor = W * (48 / 36) / np.dot(fwd, u)
    return round(W / 2 + factor * np.dot(right, u)), round(H / 2 - factor * np.dot(up, u))


def mean(a):
    return float(np.mean(a, dtype="float64"))


def psnr(d):
    mse = mean(d * d)
    return 10 * math.log10(255**2 / mse) if mse else math.inf


def tiles(error):
    # 40 × 40 cells tile 1080p exactly.
    return np.abs(error).reshape(H // 40, 40, W // 40, 40).mean((1, 3), dtype="float64")


def save_csv(name, rows):
    with (out / name).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def evaluate(scene, keys, extra=False):
    starts = holdout if extra else pairs
    selected = set(starts) | {i + 1 for i in starts}
    tag = scene + "-holdout" if extra else scene
    # The first key is always the 64 spp baseline.
    data = {k: [] for k in keys}
    truth, local = [], []
    prev = {}
    hashes = {k: set() for k in keys}
    for i, frames in enumerate(zip(*(stream(scene, k) for k in keys), strict=True)):
        if i in selected:
            ref = np.array(Image.open(tmp / f"{scene}-ref256/{i:03}.png").convert("RGB"), dtype="f")
            assert ref.shape == (H, W, 3)
            assert ref.std() > 8 and ref.mean() > 5
            ref_y = luma(ref)
        for n, (k, img) in enumerate(zip(keys, frames)):
            hashes[k].add(hashlib.sha256(img).digest())
            rgb = img.astype("f")
            y = luma(rgb)
            if n == 0:
                base = y
            gap = y - base
            dy = None if i == 0 else mean(np.abs(y - prev[k, "y"]))
            dg = None if i == 0 else mean(np.abs(gap - prev[k, "gap"]))
            data[k].append(
                dict(
                    scene=scene,
                    method=k,
                    frame=i,
                    luma=mean(y),
                    frame_change=dy,
                    vs_base64_mae=mean(np.abs(gap)),
                    vs_base64_tmae=dg,
                )
            )
            prev[k, "y"], prev[k, "gap"] = y, gap
            if i not in selected:
                continue
            residual = y - ref_y
            temp = residual - prev[k, "err"] if i - 1 in starts else None
            prev[k, "err"] = residual
            sp = tiles(residual)
            if n == 0:
                base_sp = sp
                base_tm = None if temp is None else tiles(temp)
            for metric, delta in [
                ("mae", sp - base_sp),
                ("tmae", None if temp is None else tiles(temp) - base_tm),
            ]:
                if delta is None or not n:
                    continue
                top, left = np.unravel_index(delta.argmax(), delta.shape)
                local.append(
                    dict(
                        scene=scene,
                        key=k,
                        frame=i,
                        metric=metric,
                        x=40 * left,
                        y=40 * top,
                        increase=delta[top, left],
                        above_base_share=mean(delta > 0),
                    )
                )
            actor, floor, bg = None, None, None
            if scene == "motion":
                x0, y0 = contact(i)
                e = np.abs(residual)
                actor = mean(e[y0 - 196 : y0, x0 - 108 : x0 + 108])
                floor = mean(e[y0 : min(H, y0 + 190), x0 - 150 : x0 + 170])
                bg = mean(e[:470])
            truth.append(
                dict(
                    scene=scene,
                    method=k,
                    frame=i,
                    psnr=psnr(rgb - ref),
                    ssim=ssim(y, ref_y),
                    mae=mean(np.abs(residual)),
                    tmae=None if temp is None else mean(np.abs(temp)),
                    actor_mae=actor,
                    receiver_mae=floor,
                    top_mae=bg,
                )
            )
    stats = []
    for k in keys:
        row = json.loads((tmp / f"{scene}-{k}.json").read_text())
        assert hashlib.sha256(source(scene, k).read_bytes()).hexdigest() == row["sha256"]
        assert len(hashes[k]) == N and len(data[k]) == N, (scene, k, len(hashes[k]))
        q = [f for f in truth if f["method"] == k]
        assert len(q) == 2 * len(starts)
        metrics = {}
        for field in ("psnr", "ssim", "mae", "tmae", "actor_mae", "receiver_mae", "top_mae"):
            v = [f[field] for f in q if f[field] is not None]
            metrics[field] = mean(v) if v else None
        motion = np.array([f["frame_change"] for f in data[k][1:]])
        err = np.array([f["vs_base64_tmae"] for f in data[k][1:]])
        stats.append(
            dict(
                scene=scene,
                method=k,
                seconds=row["process_s"],
                spp=row["spp"],
                anchors=row.get("anchors", 0),
                trace_s=row["trace_ms"] / 1e3,
                post_s=row["post_ms"] / 1e3,
                replay_s=row.get("replay_gpu_ms", 0) / 1e3,
                patch_s=row.get("patch_ms", 0) / 1e3,
                patch_share=row.get("patch_pixels", 0) / (N * W * H),
                misses=row.get("misses", 0),
                unique=len(hashes[k]),
                **metrics,
                min_psnr=min(f["psnr"] for f in q),
                motion_min=motion.min(),
                motion_max=motion.max(),
                mean_delta_gap=mean(err),
                p95_delta_gap=np.percentile(err, 95),
                worst_gap_frame=1 + err.argmax(),
            )
        )
    for row in stats:
        for target in [64, 8]:
            candidates = [s for s in stats if s["spp"] == target and s["anchors"] == 0]
            if not candidates:
                continue
            base = candidates[0]

            def meets(s):
                return (
                    s["psnr"] >= base["psnr"] - 0.30
                    and s["ssim"] >= base["ssim"] - 0.003
                    and s["tmae"] <= 1.1 * base["tmae"]
                )

            best = min(s["seconds"] for s in stats if s["anchors"] == 0 and meets(s))
            row[f"pass_{target}"] = meets(row)
            row[f"wall_ratio_{target}"] = base["seconds"] / row["seconds"]
            row[f"qualified_speed_{target}"] = best / row["seconds"] if meets(row) else None
        print(
            row["method"],
            np.round([row[k] for k in ("seconds", "psnr", "ssim", "tmae", "mean_delta_gap")], 5),
            row.get("pass_64"),
            row.get("pass_8"),
            flush=True,
        )
    save_csv(f"{tag}-truth.csv", truth)
    save_csv(f"{tag}-sequence.csv", [r for k in keys for r in data[k]])
    save_csv(f"{tag}-local.csv", local)
    save_csv(f"{tag}-summary.csv", stats)


if __name__ == "__main__":
    extra = sys.argv[-1] == "--holdout"
    evaluate(sys.argv[1], sys.argv[2:-1] if extra else sys.argv[2:], extra)
