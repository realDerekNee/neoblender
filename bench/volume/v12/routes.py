"""Collapse the test-only CPU event logs and check energy at seed/branch/channel level."""

import csv, sys, collections, gzip, json
from pathlib import Path
import numpy as np
from intervals import save, load, welch, share, contrast, PARTS
from measure import pieces
from run12 import folder, root, refs, sha

out = folder / "proof"


def classify(r):
    # Ordered partition. A volume NEE sample already contains a scatter.
    if int(r["wet_scatter"]):
        return "wet-continuation"
    if int(r["volumes"]):
        return "fog-continuation"
    if r["event"] == "lamp":
        if int(r["bounce"]) == 1:
            return "first-lamp"
        if int(r["alpha"]):
            return "later-lamp-alpha"
        return "later-lamp-regular"
    if r["event"] == "in_scatter":
        return "direct-" + r["zone"]
    return r["event"]


def native(d, label, shape=(12, 12), *, ledger=True):
    rows = []
    routes = []
    for f in sorted(d.glob("n-*.glass.aov")):
        name = f.name.split(".")[0]
        seed = int(name.split("-")[1])
        a = (
            np.fromfile(f, "<f4", offset=20)
            .reshape(*shape, 3, 11)[..., :3]
            .mean((0, 1), dtype=float)
        )
        raw = (
            np.fromfile(
                d / (name + ".aov"), "<f4", offset=8, count=int(np.prod(shape)) * 3
            )
            .reshape(*shape, 3)
            .mean((0, 1), dtype=float)
        )
        assert np.max(abs(a.sum(0) - raw)) < 1e-5
        for branch, color in zip(PARTS, [*a, raw]):
            rows.append(
                dict(arm=label, seed=seed, branch=branch, **dict(zip("RGB", color)))
            )
        f = d / (name + ".events.csv")
        if not ledger or not f.exists():
            continue
        by = collections.defaultdict(lambda: np.zeros(8))
        for r in load(f):
            idx = int(r["branch"])
            key = classify(r)
            red = float(r["R"])
            z = np.array(
                [float(r[c]) for c in ("R", "G", "B", "before_R", "survival_R")]
                + [red * int(r["gap_start"]), red * (int(r["alpha"]) > 0), int(r["n"])]
            )
            by[idx, key] += z
        summed = np.zeros((3, 3))
        for (idx, key), v in sorted(by.items()):
            summed[idx] += v[:3]
            routes.append(
                dict(
                    arm=label,
                    seed=seed,
                    branch=PARTS[idx],
                    event=key,
                    **dict(
                        zip(
                            [
                                "R",
                                "G",
                                "B",
                                "without_forward",
                                "survival_only",
                                "starts_in_gap_R",
                                "any_alpha_R",
                                "n",
                            ],
                            v,
                        )
                    )
                )
            )
        assert np.max(abs(summed - a)) < 2e-5
    return rows, routes


def cycles(paths, tag, crop=None):
    rows = []
    for f in paths:
        seed = int(f.stem.split("-")[-1])
        a, total, z = pieces(np.load(f))
        if crop is not None:
            a, total = a[crop], total[crop]
        values = a.mean((0, 1))
        raw = total.mean((0, 1))
        assert np.max(abs(values.sum(0) - raw)) < 1e-4, (f, values.sum(0), raw)
        for branch, color in zip(PARTS, [*values, raw]):
            rows.append(
                dict(arm=tag, seed=seed, branch=branch, **dict(zip("RGB", color)))
            )
    return rows


def matrix(rows, arm, c="R"):
    v = {(r["seed"], r["branch"]): float(r[c]) for r in rows if r["arm"] == arm}
    return np.array([[v[i, p] for p in PARTS] for i in sorted({k[0] for k in v})])


def paired(matrix, name, components=PARTS):
    return [
        dict(experiment=name, component=k, n=len(a), **welch(a))
        for k, a in zip(components, matrix.T)
    ]


def collect(tag):
    rows = []
    ledger = []
    for arm in ("stock", "prior-off"):
        r, e = native(root / (tag + "-" + arm), arm)
        assert len(r) == 128
        rows += r
        ledger += e
    save(out / "event-seeds.csv", ledger)
    stats = []
    for arm in ("stock", "prior-off"):
        for branch in PARTS[:3]:
            data = [r for r in ledger if r["branch"] == branch and r["arm"] == arm]
            for event in sorted(set(r["event"] for r in data)) + ["sum"]:
                by = collections.defaultdict(float)
                v = [r for r in data if r["event"] == event or event == "sum"]
                for k in [
                    "R",
                    "G",
                    "B",
                    "without_forward",
                    "survival_only",
                    "starts_in_gap_R",
                    "any_alpha_R",
                    "n",
                ]:
                    by[k] = sum(r[k] for r in v) / 32
                stats.append(dict(arm=arm, branch=branch, event=event, **by))
    save(out / "event-means.csv", stats)
    pairs = paired(
        matrix(rows, "prior-off") - matrix(rows, "stock"), "prior_off_minus_on"
    )
    save(out / "prior-paired.csv", pairs)
    print(
        "paired",
        [(r["component"], round(r["delta"], 7), round(r["se"], 7)) for r in pairs],
    )
    paths = sorted(refs.glob("fresh-*.npz"))
    if len(paths) == 32:
        rows += cycles(paths, "cycles", np.s_[10:22, 10:22])
        m = matrix(rows, "cycles")
        means = []
        shares = []
        for arm in ("stock", "prior-off"):
            a = matrix(rows, arm)
            means.extend(contrast(a, m, arm))
            shares.append(share(a, m, arm))
        save(out / "fresh-ci.csv", means)
        save(out / "fresh-share.csv", shares)
    save(out / "fresh-seeds.csv", rows)


if __name__ == "__main__":
    collect(sys.argv[1])
