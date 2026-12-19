"""Offline comparison of archived float32 Cycles and Metal images to the published tables."""

import csv
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np


def check(root, filename, table, tag):
    count = 0
    with zipfile.ZipFile(root / filename) as z, (root / table).open() as csvfile:
        for row in csv.DictReader(csvfile):
            name = row["name"].removeprefix("Frame ")
            ref = json.loads(z.read(name + "/reference.json"))
            meta = json.loads(z.read(name + ("/run.json" if tag == "neo" else "/render.json")))
            if tag == "neo":
                assert meta["job"]["spp"] == ref["spp"]
                meta = meta["result"]
            elif "spp" in meta:
                assert meta["spp"] == ref["spp"]
            assert meta["device"] == "metal" and meta["denoiser"] == "none" and meta["seeds"] == [117]
            assert ref["seeds"] == [42, 83] and ref["spp"] == int(row["spp"])
            a, b = (
                np.load(io.BytesIO(z.read(f"{name}/cycles{i}.npy")), allow_pickle=False).astype(float)
                for i in [42, 83]
            )
            buf = z.read(f"{name}/{tag}-0.aov")
            w, h = map(int, np.frombuffer(buf, "<u4", count=2))
            assert len(buf) == 8 + 36 * w * h and a.shape == b.shape == (h, w, 3)
            x = np.frombuffer(buf, "<f4", count=w * h * 3, offset=8).reshape(a.shape).astype(float)
            for key, err in (("neo42", x - a), ("neo83", x - b), ("cycles4283", a - b)):
                assert np.isclose(np.sqrt(np.mean(err * err)), float(row[key]), atol=1e-10, rtol=0), name
            assert np.isclose(
                float(row["ratio"]), float(row["neo42"]) / float(row["cycles4283"]), atol=1e-10, rtol=0
            )
            assert (row["passed"] == "True") == (float(row["neo42"]) < float(row["cycles4283"]))
            count += 1
    return count


if __name__ == "__main__":
    root = Path(sys.argv[1])
    for args in [
        ("nodes.zip", "coverage.csv", "neo"),
        ("frames.zip", "animation.csv", "frame"),
        ("demo-data.zip", "demo-scores.csv", "neo"),
        ("compiled-frames.zip", "compiled-animation.csv", "frame"),
        ("atlas.zip", "atlas.csv", "neo"),
        ("packed.zip", "packed.csv", "neo"),
        ("quality-frames.zip", "quality-animation.csv", "frame"),
    ]:
        if args[0].startswith(("compiled", "packed", "quality", "atlas")) and not (root / args[0]).exists():
            continue
        print(args[1], check(root, *args))
