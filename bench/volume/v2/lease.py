"""Short processes share the normal benchmark guard. Never retry Metal faults."""

import fcntl, contextlib
import re, json, os, subprocess, sys, time
from pathlib import Path

root = Path("target/vol2")
blender = "/Applications/Blender.app/Contents/MacOS/Blender"
examples = Path("target/release/examples")


@contextlib.contextmanager
def local_slot():
    # Keep this branch to one applicant per lease. Cool down after releasing
    # the global lock, so other projects can make progress.
    root.mkdir(exist_ok=True, parents=True)
    with (root / ".pace").open("a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def run(args, log, **env):
    with local_slot():
        out = _run(args, log, **env)
        ms = 0
        for line in out.splitlines():
            if line.startswith("V2JSON "):
                ms = json.loads(line[7:])["seconds"] * 1000
            elif ".png metal " in line and len(line.split()) == 8:
                ms += float(line.split()[-1])
        time.sleep(max(1.8, ms * 0.00053))
        return out


def _run(args, log, **env):
    e = dict(
        os.environ,
        NB_RENDER_CORE="1",
        NB_WAVEFRONT="1",
        NB_ADAPTIVE="0",
        RAYON_NUM_THREADS="4",
        NB_BENCH_STOP_ON_RESET="1",
        NB_BENCH_TIMEOUT_S="55",
        BENCH_REQUIRE_GPU="1",
        NB_DENOISER="quality",
        DENOISE="1",
    )
    e.update(env)
    for _ in range(3):
        job = subprocess.run(
            [sys.executable, "bench/core/quiet.py", *map(str, args)], text=True, capture_output=True, env=e
        )
        with log.open("a") as f:
            f.write(job.stderr + job.stdout)
        if job.returncode == 75 and "DISCARD" in job.stderr:
            time.sleep(1)
        else:
            break
    if job.returncode:
        raise SystemExit((job.stderr + job.stdout)[-1800:] or job.returncode)
    return job.stdout


def canonical(p):
    # The native marcher's step count doesn't affect the exported Cycles field.
    # The same holds for directional proposals, which are never Blender inputs.
    text = re.sub(r",liquid_guide=\([^)]+\)", "", p.read_text())
    text = re.sub(r",liquid_ior=[0-9.]+", "", text)
    return re.sub(r"smoke_steps=\d+", "smoke_steps=X", text)


def reference(name, width, samples, count, tag="hero"):
    src = root / (name + ".nb")
    dest = root / tag / name
    dest.mkdir(exist_ok=True, parents=True)
    snap = dest / src.name
    if not snap.exists():
        snap.write_bytes(src.read_bytes())
    elif canonical(snap) != canonical(src):
        raise ValueError("reference scene changed")
    ir = dest / "scene.json"
    if not ir.exists():
        with local_slot():
            staging = ir.with_suffix(".tmp")
            with staging.open("wb") as f:
                subprocess.run(
                    [examples / "volume_ir", snap],
                    stdout=f,
                    check=True,
                    env=dict(os.environ, RAYON_NUM_THREADS="4"),
                )
            staging.replace(ir)
    table = dest / "timings.jsonl"
    rows = [json.loads(x) for x in table.read_text().splitlines()] if table.exists() else []
    for i in range(count):
        if i < len(rows):
            assert rows[i]["i"] == i and rows[i]["samples"] == samples
            continue
        out = run(
            [
                blender,
                "-b",
                "--factory-startup",
                "-t",
                4,
                "--python-exit-code",
                1,
                "--python",
                "bench/volume/v2/ref_blender.py",
                "--",
                ir,
                dest,
                width,
                samples,
                i,
                count,
            ],
            dest / "ref.log",
        )
        row = next(json.loads(l[7:]) for l in out.splitlines() if l.startswith("V2JSON "))
        print(name, i, row, flush=True)
        assert row["net"] > 0
        with table.open("a") as f:
            print(json.dumps(row), file=f)


if __name__ == "__main__":
    reference(sys.argv[1], 1920, int(sys.argv[2]), int(sys.argv[3]))
