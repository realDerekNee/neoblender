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
            # Deliberately independent of gates.assess, using the archived
            # float planes rather than trusting the reported pass or numerator.
            norm = lambda v: float(np.linalg.norm(v.ravel()) / np.sqrt(v.size))
            ref = (a + b) / 2
            noise = norm(a - b)
            assert noise > 0
            r, s = norm(x - a) / noise, norm(x - b) / noise
            rgb = ref.mean((0, 1))
            scale = float(rgb.mean())
            assert scale > 0
            delta = (x - ref).mean((0, 1))
            dc = float(delta.mean() / scale)
            channels = float(max(abs(delta) / np.maximum(rgb, 0.01 * scale)))
            tiles = []
            for iy, rr in enumerate(np.array_split(np.arange(h), min(h, 4))):
                for ix, cc in enumerate(np.array_split(np.arange(w), min(w, 4))):
                    ij = np.ix_(rr, cc)
                    target = ref[ij].mean((0, 1))
                    biases = (x[ij].mean((0, 1)) - target) / np.maximum(target, 0.05 * scale)
                    tiles.extend((float(t), ix, iy, ch) for t, ch in zip(biases, "RGB"))
            tile, tx, ty, channel = max(tiles, key=lambda z: abs(z[0]))
            for key, value in {
                "ratio": max(r, s),
                "ratio_42": r,
                "ratio_83": s,
                "energy_pct": dc * 100,
                "channel_pct": channels * 100,
                "worst_tile_channel_pct": abs(tile) * 100,
                "signed_tile_pct": tile * 100,
            }.items():
                assert np.isclose(float(row[key]), value, atol=1e-8, rtol=1e-11), (name, key)
            assert (int(row["tile_x"]), int(row["tile_y"]), row["tile_channel"]) == (tx, ty, channel), name
            energy = abs(dc) <= 0.02 and channels <= 0.03
            for key, value in {
                "local_diagnostic": abs(tile) <= 0.06,
                "energy_ok": energy,
                "both_seeds": max(r, s) <= 1,
                "passed": max(r, s) <= 1 and energy,
            }.items():
                assert row[key] == str(bool(value)), (name, key)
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
