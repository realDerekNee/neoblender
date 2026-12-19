"""Run from repository root on macOS. Each job holds one short GPU lease."""

import json
import os
from pathlib import Path
import subprocess
import sys
import time

out = Path("target/vol")


def run(scene, tag, spp, runs=4, denoise=False, width=384, bounces=0, src=None, binary=None, **overrides):
    dest = out / tag
    dest.mkdir(exist_ok=True, parents=True)
    table = dest / "times.jsonl"
    if table.exists() and any(json.loads(line)["scene"] == scene for line in table.read_text().splitlines()):
        raise ValueError(f"{scene} already exists in {tag}, choose a fresh tag or output tree")
    height = width * 9 // 16
    src = src or f"bench/volume/{scene}.nb"
    env = dict(
        os.environ,
        NB_RENDER_CORE="1",
        NB_WAVEFRONT="1",
        NB_ADAPTIVE="0",
        BENCH_REQUIRE_GPU="1",
        NB_BENCH_STOP_ON_RESET="1",
        NB_BENCH_TIMEOUT_S="70",
        RAYON_NUM_THREADS="4",
        DENOISE=str(int(denoise)),
    )
    env.update(overrides)
    if tag.startswith("cy"):
        ir = dest / f"{scene}.json"
        with ir.open("wb") as f:
            subprocess.run(["target/release/examples/volume_ir", src], stdout=f, check=True)
        args = [
            "/Applications/Blender.app/Contents/MacOS/Blender",
            "-b",
            "-t",
            "4",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "--python",
            "bench/volume/cycles.py",
            "--",
            ir,
            dest,
            width,
            height,
            spp,
            runs,
            int(denoise),
            bounces,
        ]
    else:
        binary = binary or ("target/base" if tag.startswith("base") else "target/release/examples")
        args = [binary + "/gpu_bench", "still", src, width, height, spp, runs, dest]
    print(scene, tag, spp, flush=True)
    log = dest / f"{scene}.log"
    for attempt in range(3):
        job = subprocess.run(
            [sys.executable, "bench/core/quiet.py", *map(str, args)],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        with log.open("a") as f:
            f.write(job.stdout)
        if job.returncode != 75 or "DISCARD" not in job.stdout:
            break
        time.sleep(1)
    if job.returncode:
        sys.exit(job.stdout[-1500:] or job.returncode)
    with table.open("a") as f:
        for line in job.stdout.splitlines():
            if line.startswith(("{", "CYCLESJSON ")):
                rec = line.removeprefix("CYCLESJSON ")
                print(rec, file=f)
                print(rec, flush=True)
    time.sleep(0.6)


if __name__ == "__main__":
    for item in sys.argv[1:]:
        run(**json.loads(item))
