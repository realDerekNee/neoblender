"""Recompute the gate from a saved report alone. Requires NumPy, no Blender or GPU."""

import csv
import json
import sys
from math import isclose, sqrt
from pathlib import Path

import numpy as np


def rmse(x, y):
    d = x.astype(np.float64) - y
    return sqrt(np.sum(d * d, dtype=np.float64) / d.size)


def verify(root):
    runs = json.loads((root / "runs.json").read_text())
    with (root / "coverage.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert set(runs) == {r["case"] for r in rows} and len(runs) == len(rows)
    assert len({v["sha256"]["production"] for v in runs.values()}) == 1
    primary = []
    alternate = []
    symmetric = []
    with np.load(root / "raw-linear.npz", allow_pickle=False) as data:
        assert len(data.files) == 3 * len(rows)
        for row in rows:
            name = row["case"]
            report = runs[name]
            assert report["job"]["spp"] == 64 and report["result"]["seeds"] == [117]
            assert report["result"]["device"] == "metal" and report["result"]["denoiser"] == "none"
            a, b, x = (data[f"{name}__{k}"] for k in ("cycles42", "cycles83", "neo117"))
            side = 180 if name == "Monster" else 128
            assert a.shape == b.shape == x.shape == (side, side, 3)
            assert all(f.dtype == np.float32 and np.isfinite(f).all() for f in (a, b, x))
            gate = rmse(a, b)
            first = rmse(x, a)
            second = rmse(x, b)
            rgb = (a.astype(float) + b).mean((0, 1)) / 2
            delta = x.astype(float).mean((0, 1)) - rgb
            mean = float(rgb.mean())
            both = max(first, second) <= gate
            energy = (
                mean > 0
                and abs(delta.mean()) <= 0.02 * mean
                and all(abs(delta) <= 0.03 * np.maximum(rgb, 0.01 * mean))
            )
            passed = both and energy
            if name != "Simple":
                symmetric.append(passed)
            legacy = "ratio_83" not in row
            ratio = (first if legacy else max(first, second)) / gate
            for key, value in [("neo_A", first), ("A_B", gate), ("neo_B", second), ("ratio", ratio)]:
                assert isclose(float(row[key]), value, rel_tol=1e-11), (name, key)
            assert str(first < gate if legacy else passed) == row["passed"]
            if name not in ("Simple", "Monster"):
                assert row["path"] == "nodes", name
                primary.append(first / gate)
                alternate.append(second / gate)
            else:
                print(f"{name}  against 42 = {first / gate:.6f}  against 83 = {second / gate:.6f}")
    print(f"{len(rows)} triplets checked")
    for seed, values in [(42, primary), (83, alternate)]:
        print(
            f"Graph cases against {seed}   {sum(x < 1 for x in values)}/{len(values)} passed   median {np.median(values):.6f}   max {max(values):.6f}"
        )
    print("Dual-seed and mean gate, graphs plus Monster", sum(symmetric), len(symmetric))
    return all(symmetric)


if __name__ == "__main__":
    sys.exit(0 if verify(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent) else 1)
