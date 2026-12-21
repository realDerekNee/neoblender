"""Where did the paired change land? Partition recorded radiance by endpoint.
This is a contrast between two Neo estimators, not a Cycles path decomposition.
Light indices refer only to the exported diagnostic scene, as checked in sources.py.
"""

import csv
import gzip
import sys
from pathlib import Path

import numpy as np

from intervals import PARTS, load, save, welch

BINS = (
    "wet_surface_spot",
    "other_surface_spot",
    "other_surface",
    "other_endpoint",
    "all",
)


def partition(path):
    z = np.zeros((4, 5))
    with gzip.open(path, "rt", newline="") as f:
        for row in csv.DictReader(f):
            if row["event"] != "surface":
                j = 3
            elif int(row["light"]) not in (6, 7):
                j = 2
            else:
                j = 0 if int(row["wet_scatter"]) else 1
            z[int(row["branch"]), j] += float(row["R"])
    z[:3, 4] = z[:3, :4].sum(1)
    z[3] = z[:3].sum(0)
    return z


def read_window(base, label, region, expected):
    v = {}
    paths = (
        ["amounts" if label == "stock" else label]
        if region == "tiny"
        else [("" if label == "stock" else label) + f"wide{i}" for i in range(3)]
    )
    for key in paths:
        for path in sorted((base / "events" / key).glob("n-*.events.csv.gz")):
            seed = int(path.name.split(".")[0].split("-")[1])
            assert seed not in v
            z = partition(path)
            for k, name in enumerate(PARTS):
                assert abs(z[k, 4] - expected[seed, name]) < 2e-6, (
                    path,
                    name,
                    z[k, 4],
                    expected[seed, name],
                )
            v[seed] = z
    assert len(v) == (32 if region == "tiny" else 3) and len(expected) == 4 * len(v)
    return v


def compute(base):
    per_seed, summary = [], []
    new = load(base / "marginal-seeds.csv")
    for region, table, arm in [("tiny", "fresh", "stock"), ("body", "wide", "cpu")]:
        before = {
            (int(r["seed"]), r["branch"]): float(r["R"])
            for r in load(base / (table + "-seeds.csv"))
            if r["arm"] == arm
        }
        after = {
            (int(r["seed"]), r["branch"]): float(r["R"])
            for r in new
            if r["region"] == region and r["arm"] == "marginal"
        }
        assert before.keys() == after.keys()
        a = read_window(base, "stock", region, before)
        b = read_window(base, "marginal", region, after)
        assert a.keys() == b.keys()
        for i, branch in enumerate(PARTS):
            for j, group in enumerate(BINS):
                tag = dict(region=region, branch=branch, group=group)
                da = []
                for seed in sorted(a):
                    x, y = a[seed][i, j], b[seed][i, j]
                    da.append(y - x)
                    per_seed.append(
                        dict(**tag, seed=seed, before=x, after=y, delta=y - x)
                    )
                summary.append(dict(**tag, n=len(da), **welch(da)))
    return per_seed, summary


if __name__ == "__main__":
    base = Path(sys.argv[1]) / "proof"
    for suffix, rows in zip(("seeds", "ci"), compute(base)):
        p = base / ("trace-effect-" + suffix + ".csv")
        if "--verify" not in sys.argv:
            save(p, rows)
        else:
            old = load(p)
            assert len(rows) == len(old)
            for actual, stored in zip(rows, old):
                assert actual.keys() == stored.keys()
                for key, x in actual.items():
                    if isinstance(x, str):
                        assert x == stored[key]
                    else:
                        assert np.isclose(x, float(stored[key]), atol=1e-12, rtol=1e-10)
    print("paired endpoint partitions verified")
