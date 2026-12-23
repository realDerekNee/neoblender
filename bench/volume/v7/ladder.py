"""Threshold/cap search, never accepting a contaminated process or discarding slow frames."""

import json, sys, time, os
from pathlib import Path
from references import key, names, frames, root
from slot import v, base, dispatch, lease
from PIL import Image

product = os.getenv("NB_VOLUME_PROFILE") == "r6"
directory = (base / "port6" if product else base) / "ladder"


def data():
    src = directory / "raw.jsonl"
    return [json.loads(s) for s in src.read_text().splitlines()] if src.exists() else []


def path(n, i, cap, q):
    return directory / f"{n}-{i:02d}-{cap:04d}-{q}.png"


def run(todo):
    directory.mkdir(exist_ok=True, parents=True)
    while todo:
        done = {r["path"] for r in data()}
        tasks = [
            [n, i, cap, q / 10000, str(root / "hero" / key(n, i) / "scene.json"), str(path(n, i, cap, q))]
            for n, i, cap, q in todo
            if str(path(n, i, cap, q)) not in done
        ]
        if not tasks:
            return
        jobs = directory / f"next-{os.getpid()}.json"
        jobs.write_text(json.dumps(tasks[:24]))
        log = directory / "blender.log"
        cmd = [
            lease.blender,
            "-b",
            "--factory-startup",
            "-t",
            4,
            "--python-exit-code",
            1,
            "--python",
            v / "adaptive_blender.py",
            "--",
            jobs,
        ]
        output, cost = dispatch(cmd, log)
        rows = [json.loads(s[5:]) for s in output.splitlines() if s.startswith("R7CY ")]
        assert rows and len(rows) <= 24
        for j, (r, expected) in enumerate(zip(rows, tasks)):
            assert (
                r["path"] == expected[-1]
                and r["render_s"] > 0
                and r["adaptive"]
                and r["denoiser"] == "OPENIMAGEDENOISE"
            )
            if product:
                assert (r["indirect"], r["blur"], r["glossy"]) == (0, 0, 8)
            with Image.open(r["path"]) as f:
                assert f.size == (1920, 1080)
                f.verify()
            r.update(first=(j == 0), process_s=cost, per_call=len(rows))
            with (directory / "raw.jsonl").open("a") as fd:
                print(json.dumps(r), file=fd)
            print(
                r["scene"],
                r["frame"],
                r["max_spp"],
                round(r["threshold"], 5),
                round(r["render_s"], 3),
                flush=True,
            )


if __name__ == "__main__":
    mode = sys.argv[1]
    cases = frames if mode == "all" else (6, 31, 36)
    tests = [list(map(int, job.split(","))) for job in sys.argv[2:]]
    run([(n, i, cap, q) for cap, q in tests for i in cases for n in names])
