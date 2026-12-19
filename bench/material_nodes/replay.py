"""Replay evaluated frames at fixed spp, checking selected standalone renders.

Feed the output of animation.py --reference --keep to this script. A new
directory keeps the previous batch and the CPU seeds intact.
"""

import argparse
import json
import os
import shutil
from pathlib import Path

import animation
import numpy as np
import render
from gates import assess


def replay(source, dest, mode):
    if animation.lease():
        raise RuntimeError("run inside lock.sh")
    os.environ["NB_COMPILE_NODES"] = mode
    frames = []
    samples = set()
    for snapshot in sorted(source.glob("[0-9]*/scene.json")):
        folder = snapshot.parent
        frame = int(folder.name)
        refs = json.loads((folder / "reference.json").read_text())
        if refs["seeds"] != [42, 83]:
            raise ValueError("expected two Cycles seeds")
        samples.add(refs["spp"])
        frames.append(frame)
        # Copy source data only. Old output images cannot satisfy a failed render.
        target = dest / folder.name
        target.mkdir(parents=True, exist_ok=False)
        for file in folder.iterdir():
            if file.name.startswith(("frame.", "frame-", "neo.", "neo-", "render.", "run.", "probe")):
                continue
            if file.is_file():
                shutil.copyfile(file, target / file.name)
    if not 1 <= len(frames) <= 16 or len(samples) != 1:
        raise ValueError("expected one batch at fixed spp")
    animation.render_frames(dest, frames, samples.pop(), 117, True)
    summary = []
    for i, frame in enumerate(frames):
        folder = dest / f"{frame:06d}"
        (a, b, rgb), (_, _, _, bias) = render.score(folder, "frame")
        record = dict(frame=frame, **assess(a, b, rgb), bias=bias)
        if i in (0, (len(frames) - 1) // 2, len(frames) - 1):
            render.render(folder, leased=True)
            standalone = render.score(folder)[0][2]
            record["max_abs"] = float(np.max(np.abs(standalone - rgb)))
            np.testing.assert_allclose(standalone, rgb, atol=1.0e-5, rtol=1.0e-5)
        summary.append(record)
        print(record, flush=True)
    (dest / "comparison.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    opts = p.add_mutually_exclusive_group()
    opts.add_argument("--compiled", action="store_true")
    opts.add_argument("--quality", action="store_true")
    args = p.parse_args()
    replay(args.source, args.dest, "quality" if args.quality else "1" if args.compiled else "0")
