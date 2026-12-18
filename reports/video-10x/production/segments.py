"""Time independent segments, reject corrupt outputs, join by stream copy."""

import hashlib
import json
import subprocess
import sys
import time

import numpy as np
from time_run import run, tmp


def quality_check(path, count):
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            path,
            "-vf",
            "scale=320:180",
            "-pix_fmt",
            "gray",
            "-f",
            "rawvideo",
            "-",
        ]
    )
    if len(raw) != count * 320 * 180:
        return False
    frames = np.frombuffer(raw, np.uint8).astype("f").reshape(count, -1)
    d = np.abs(np.diff(frames, axis=0)).mean(axis=1)
    # Compare to the local median. Two jumps next to a corrupt frame can
    # bias a short chunk mean enough to hide that same corruption.
    neighbors = np.pad(d, (4, 4), mode="reflect")
    usual = np.median(np.lib.stride_tricks.sliding_window_view(neighbors, 9), axis=1)
    return d.min() > 0.06 and np.all(d < np.maximum(2.0 * usual, 1.5))


def export(scene, key, samples, length=20, mode="split", **settings):
    assert 240 % length == 0
    label = f"{scene}-{key}"
    shots = []
    rejected = []
    for a in range(0, 240, length):
        record = tmp / f"{label}-{a:03}.json"
        if record.exists():
            row = json.loads(record.read_text())
            assert row["start"] == a and row["count"] == length and row["spp"] == samples
            assert row["mode"] == mode and row["settings"] == settings
            video = tmp / f"{scene}-{row['key']}.mp4"
            if (
                video.exists()
                and hashlib.sha256(video.read_bytes()).hexdigest() == row["sha256"]
                and quality_check(video, length)
            ):
                shots.append(row)
                continue
            rejected.append(row)
        for trial in range(5):
            name = f"{key}-{a:03}-{trial}"
            path = tmp / f"{scene}-{name}.mp4"
            if path.exists():
                continue
            row = run(scene, name, samples, mode, a, length, **settings)
            if not row["code"] and mode == "shot":
                assert row["anchors"] == settings["ANIM_SHOT"] and row["patch_pixels"] > 0
                if "ANIM_SHOT_MOVER" in settings:
                    assert row["moved_tris"] > 0
            if not row["code"] and not row["errors"] and quality_check(path, length):
                record.write_text(json.dumps(row))
                shots.append(row)
                break
            rejected.append(row)
        else:
            raise RuntimeError(f"no valid export at frame {a}")
    files = tmp / f"{label}.txt"
    files.write_text("".join(f"file '{scene}-{r['key']}.mp4'\n" for r in shots))
    full = tmp / f"{label}.mp4"
    t = time.perf_counter()
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            files,
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            full,
        ],
        check=True,
    )
    join = time.perf_counter() - t
    assert quality_check(full, 240)
    summary = dict(
        scene=scene,
        key=key,
        spp=samples,
        frames=240,
        mode=mode,
        chunk_size=length,
        join_s=join,
        process_s=sum(x["process_s"] for x in shots) + join,
        sha256=hashlib.sha256(full.read_bytes()).hexdigest(),
        chunks=[x["key"] for x in shots],
        rejected=[x["key"] for x in rejected],
    )
    for field in ("trace_ms", "post_ms", "geometry_ms", "load_s", "pipe_ms", "flush_ms"):
        summary[field] = sum(x[field] for x in shots)
    if mode == "shot":
        summary["settings"] = settings
        for field in (
            "anchors",
            "anchor_ms",
            "replay_gpu_ms",
            "patch_pixels",
            "patch_ms",
            "misses",
            "moved_tris",
        ):
            summary[field] = sum(x[field] for x in shots)
    (tmp / f"{label}.json").write_text(json.dumps(summary))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    export(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), *sys.argv[5:])
