"""Resubmit isolated luminance pulses from the raw roll before continuous encoding."""

import json
import os
import subprocess as sp
import time
import numpy as np
from PIL import Image
from deliver8 import here, work, root, digest, finish, bytes_per


def luminance(file, index):
    with file.open("rb") as source:
        source.seek(index * bytes_per)
        raw = source.read(bytes_per)
    assert len(raw) == bytes_per
    return np.asarray(Image.frombytes("RGBA", (1920, 1080), raw).convert("L").resize((320, 180)))


def flagged(x):
    # Only a one-frame excursion has two large differences. Ignore tiles
    # with consistently large motion by subtracting their own local median.
    diff = np.abs(np.diff(x.astype("f"), axis=0))
    v = np.minimum(diff[1:], diff[:-1]).reshape(238, 9, 20, 16, 20).mean(axis=(2, 4))
    windows = np.lib.stride_tricks.sliding_window_view(
        np.pad(v, ((4, 4), (0, 0), (0, 0)), mode="reflect"), 9, axis=0
    )
    val = (v - np.median(windows, axis=-1)).max(axis=(1, 2))
    return (1 + np.flatnonzero(val > 8.0)).tolist(), float(val.max())


def check_frames(binary, source, directory, record, chunks, variant):
    assert digest(binary) == record["program"]
    start = time.perf_counter()
    env = {k: v for k, v in os.environ.items() if not k.startswith(("NB_", "HB_", "NEOBLENDER_"))}
    env.update(NB_CACHE_DIR=str(work / "cache"), NB_ANIM_TRANSPORT=variant)
    snaps = []
    stack = np.stack([luminance(file, index) for file, index in chunks])
    record["scan"] = []
    record["repairs"] = []
    for round_id in range(4):
        bad, peak = flagged(stack)
        print("scan", round_id, bad, peak, flush=True)
        record["scan"].append(bad)
        snaps.append(stack.copy())
        if not bad:
            break
        if len(bad) > 12 or round_id == 3:
            raise ValueError("widespread or recurring inconsistency; withhold film")
        for i in bad:
            env["NB_ANIM_SHOT_SPAN"] = f"{i},1"
            for n in range(8):
                dest = directory / f"retrace-{round_id}-{i}-{n}.rgba"
                assert not dest.exists()
                tic = time.perf_counter()
                job = sp.run(
                    [binary, source, "1920", "1080", "4", "roll", "0", "240", dest],
                    env=env,
                    capture_output=True,
                    text=True,
                )
                dt = time.perf_counter() - tic
                dest.with_suffix(".log").write_text(job.stderr)
                stats = [
                    json.loads(line[10:])
                    for line in job.stderr.splitlines()
                    if line.startswith("transport ")
                ]
                row = dict(
                    frame=i,
                    code=job.returncode,
                    name=dest.name,
                    wall=dt,
                    stats=stats,
                    detail=job.stderr[-420:] if job.returncode else "",
                )
                record["repairs"].append(row)
                print("retrace", i, n, job.returncode, dt, flush=True)
                (directory / "repair-log.json").write_text(json.dumps(record))
                if job.returncode:
                    if "command buffer" not in job.stderr.lower() and "kIOGPU" not in job.stderr:
                        raise RuntimeError(job.stderr[-420:])
                    continue
                assert (
                    len(stats) == 1
                    and dest.stat().st_size == bytes_per
                    and json.loads(job.stdout)["frames"] == 1
                )
                chunks[i] = (dest, 0)
                row["sha"] = digest(dest)
                stack[i] = luminance(dest, 0)
                break
            else:
                raise RuntimeError("retrace exhausted")
    np.savez_compressed(here / (record["tag"] + "-checks.npz"), inputs=np.stack(snaps))
    record["scan_wall"] = time.perf_counter() - start
    (directory / "repair-log.json").write_text(json.dumps(record))


def resume(tag):
    # Recover a raw roll left behind by a rejected encoded segment.
    # Use filesystem times instead of pretending the gap never happened.
    directory = work / ("video-" + tag)
    record = json.loads((directory / "partial.json").read_text())
    assert record["tag"] == tag and not record["parts"] and record["scene"] == "classroom"
    assert record["attempts"][-1]["code"] == 0
    start_epoch = int((directory / "attempt-0.log").stat().st_birthtime)
    now = time.time()
    start = time.perf_counter() - (now - start_epoch)
    record["start_epoch"] = start_epoch
    record["trace_wall"] = (directory / "partial.json").stat().st_mtime - start_epoch
    record["resume_epoch"] = now
    record["rejected"] = [
        dict(name=file.name, sha=digest(file), modified=file.stat().st_mtime)
        for file in sorted(directory.glob("*.mp4"))
    ]
    dst = directory / "recovered"
    dst.mkdir()
    chunks = []
    for v in record["attempts"]:
        assert len(chunks) == v["first"]
        chunks.extend((directory / f"attempt-{v['index']}.rgba", k) for k in range(v["frames"]))
    assert len(chunks) == 240
    check_frames(
        work / "transport", root / ".experiment/r2/classroom", dst, record, chunks, record["variant"]
    )
    finish(record, dst, chunks, here / (tag + ".mp4"), start)


if __name__ == "__main__":
    import sys

    resume(sys.argv[1])
