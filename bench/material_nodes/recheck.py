"""Re-evaluate archived R3 images without touching the original scores or seeds."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from gates import assess


def recheck(root, output, audit=None):
    with (root / "coverage.csv").open() as f:
        original = list(csv.DictReader(f))
    runs = json.loads((root / "runs.json").read_text())
    assert len(original) == len(runs) == 56
    rows = []
    with np.load(root / "raw-linear.npz", allow_pickle=False) as images:
        assert len(images.files) == 3 * len(original)
        for old in original:
            name = old["case"]
            run = runs[name]
            assert run["job"]["spp"] == 64 and run["result"]["seeds"] == [117]
            assert run["result"]["device"] == "metal" and run["result"]["denoiser"] == "none"
            a, b, x = (images[name + "__" + s] for s in ("cycles42", "cycles83", "neo117"))
            v = assess(a, b, x)
            assert np.isclose(v["ratio_42"], float(old["ratio"]), rtol=1e-10, atol=0), name
            rows.append(dict(case=name, original=old["passed"], **v))
    if audit:
        with audit.open() as f:
            independent = {r["case"]: r for r in csv.DictReader(f)}
        assert len(independent) == len(rows)
        for r in rows:
            other = independent[r["case"]]
            for k in ("ratio_42", "ratio_83", "energy_pct", "channel_pct", "worst_tile_channel_pct"):
                assert np.isclose(float(r[k]), float(other[k]), rtol=0, atol=1e-8), (r["case"], k)
            assert str(r["passed"]) == other["proposed"]
            assert str(r["local_diagnostic"]) == other["local_diagnostic"]
    with output.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    nodes = [r for r in rows if r["case"] not in ("Simple", "Monster")]
    print(
        "Nodes",
        sum(r["passed"] for r in nodes),
        len(nodes),
        "local failures",
        [(r["case"], r["signed_tile_pct"]) for r in nodes if not r["local_diagnostic"]],
    )
    print("Gate failures", [r["case"] for r in rows if not r["passed"]])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--audit", type=Path)
    args = p.parse_args()
    recheck(args.archive, args.output, args.audit)
