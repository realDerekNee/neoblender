"""Local end-to-end measurement, including loading the GLB, AS builds and encoder shutdown."""

import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

root = Path(__file__).resolve().parents[3]
tmp = root / ".experiment/r2"


def run(scene, name, samples, mode, start=0, count=240, **settings):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("NB_", "HB_", "NEOBLENDER_"))}
    env.update(NB_CACHE_DIR=str(tmp / "cache"))
    env.update({f"NB_{k}": str(v) for k, v in settings.items()})
    exe = tmp / ("original" if mode in ("split", "video", "ref", "still", "fine") else "experiment")
    label = f"{scene}-{name}"
    folder = tmp / scene
    if mode in ("ref", "still"):
        dest = tmp / label
    else:
        dest = tmp / (label + ".mp4")
    args = [
        str(exe),
        str(folder),
        "1920",
        "1080",
        str(samples),
        "video" if mode == "shot" else mode,
        str(start),
        str(count),
        str(dest),
    ]
    print(time.strftime("%H:%M:%S"), label, "begin", flush=True)
    with (tmp / (label + ".stderr")).open("w") as f:
        t = time.perf_counter()
        r = subprocess.run(args, env=env, cwd=root, stdout=subprocess.PIPE, stderr=f, text=True)
        wall = time.perf_counter() - t
    err = (tmp / (label + ".stderr")).read_text()
    row = dict(
        scene=scene,
        key=name,
        mode=mode,
        settings=settings,
        process_s=wall,
        start=start,
        count=count,
        code=r.returncode,
        errors=[
            line
            for line in err.splitlines()
            if any(v in line.lower() for v in ["error", "failed", "fallback", "panic", "hang"])
        ],
    )
    if mode in ("fine", "ref") and r.returncode == 0:
        ends = [float(x) for x in re.findall(r"^frame [0-9]+ at ([.0-9]+)s", err, re.M)]
        row["frame_s"] = [round(t1 - t0, 4) for t1, t0 in zip(ends, [0.0, *ends])]
        if len(ends) != count or min(row["frame_s"]) < 0.15 * (wall / count):
            row["errors"].append("inconsistent frame timing")
    if not r.returncode:
        row.update(json.loads(r.stdout))
        for line in err.splitlines():
            if line.startswith("shot "):
                row.update(json.loads(line[5:]))
        if dest.is_file():
            row["sha256"] = hashlib.sha256(dest.read_bytes()).hexdigest()
    with (tmp / "timing.jsonl").open("a") as f:
        print(json.dumps(row), file=f)
    print(time.strftime("%H:%M:%S"), json.dumps(row), flush=True)
    return row


if __name__ == "__main__":
    s, name, n, mode, a, b, *opts = sys.argv[1:]
    r = run(s, name, int(n), mode, int(a), int(b), **dict(x.split("=", 1) for x in opts))
    if r["code"]:
        sys.exit(1)
