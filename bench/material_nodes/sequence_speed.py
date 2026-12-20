"""Time the evaluated Wave animation and the ramp-midpoint control under the GPU lease.

Use a fresh output directory and the snapshots from animation.py --keep.
Run replay.py separately to gate the compiled frames on the two Cycles seeds.
"""

import argparse
import contextlib
import io
import json
import os
import shutil
import statistics
import time
from pathlib import Path
from unittest.mock import patch

import animation
from performance import fixed_comparison


def prepare(source, out):
    frames = []
    samples = set()
    graph, fixed = out / "graph", out / "fixed"
    fixed.mkdir(parents=True)
    for scene in sorted(source.glob("[0-9]*/scene.json")):
        src = scene.parent
        frame = int(src.name)
        if src.name != f"{frame:06d}":
            raise ValueError("expected six-digit snapshot folders")
        ref = json.loads((src / "reference.json").read_text())
        if ref["seeds"] != [42, 83]:
            raise ValueError("missing reference pair")
        samples.add(ref["spp"])
        dst = graph / src.name
        dst.mkdir(parents=True)
        for f in src.iterdir():
            if f.name == "scene.json" or f.suffix in {".bin", ".gz", ".rgba", ".tga", ".hdr"}:
                shutil.copyfile(f, dst / f.name)
        fixed_comparison(dst).rename(fixed / src.name)
        frames.append(frame)
    if not 2 <= len(frames) <= 16 or len(samples) != 1:
        raise ValueError("expected one fixed-spp sequence with 2–16 frames")
    return frames, samples.pop()


def measure(source, out, mode, repeats):
    if animation.lease():
        raise RuntimeError("missing GPU lease")
    if repeats < 1 or mode not in ("1", "quality"):
        raise ValueError("invalid mode or repeat count")
    frames, spp = prepare(source, out)
    results = []
    for trial, kind in enumerate(("fixed", "graph", "graph", "fixed") * repeats):
        directory = out / kind
        compilation = mode if kind == "graph" else "0"
        log = io.StringIO()
        with patch.dict(os.environ, NB_DEBUG="1", NB_COMPILE_NODES=compilation), contextlib.redirect_stdout(log):
            start = time.perf_counter()
            animation.render_frames(directory, frames, spp, 117, probe=False)
            wall = (time.perf_counter() - start) * 1000
        (out / f"{trial}-{kind}.log").write_text(log.getvalue())
        count = log.getvalue().count("material nodes: specialized")
        if count != (len(frames) if kind == "graph" else 0):
            raise RuntimeError(f"unexpected specialized frame count {count} in {kind}")
        rows = [json.loads((directory / f"{i:06d}/render.json").read_text()) for i in frames]
        for frame, row in zip(frames, rows):
            if row["binary_sha256"] != rows[0]["binary_sha256"] or row["compilation"] != compilation:
                raise RuntimeError("inconsistent executable or compilation")
            results.append(dict(trial=trial, kind=kind, frame=frame, cold=frame == frames[0], spp=spp,
                                ms=row["ms"][0], trace_ms=row["trace_ms"][0], batch_ms=wall, mode=compilation,
                                binary_sha256=row["binary_sha256"]))
        (out / "samples.json").write_text(json.dumps(results, indent=2))
    if len({row["binary_sha256"] for row in results}) != 1:
        raise RuntimeError("executable changed during measurement")
    summary = {}
    for key in ("ms", "trace_ms", "batch_ms"):
        medians = {}
        for kind in ("fixed", "graph"):
            values = [r[key] for r in results if r["kind"] == kind and r["cold"] == (key == "batch_ms")]
            medians[kind] = statistics.median(values)
        summary[key] = dict(**medians, ratio=medians["graph"] / medians["fixed"])
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--mode", choices=("1", "quality"), default="1")
    p.add_argument("--repeats", type=int, default=2)
    args = p.parse_args()
    print(measure(args.source, args.out, args.mode, args.repeats))
