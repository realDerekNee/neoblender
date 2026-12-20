"""Separate the long reflected stripe, the inner rectangle and 16-tile residual.
No feedback from the offline measurements is available to rendering code.
"""

import sys
from pathlib import Path

import numpy as np
from paired_pacing import save
from product_linear import load
from trace_amber_reference import IDS, blocks
from trace_closeup import stat
from trace_flux import refs
from trace_glass_ab import SCENE, SEEDS
from trace_plate import smooth
from trace_sparse_cpu import WINDOW


def image(p):
    a = np.memmap(p, dtype="<f4", mode="r", shape=(720, 1280, 3))
    assert np.isfinite(a).all()
    return a


def base(a):
    z = a.mean(2)
    v = z[10:54].mean(0)
    h = z[:, 10:37].mean(1)
    return np.array(
        [
            v[7:12].mean() - v[:3].mean(),
            v[39:44].mean() - v[-5:].mean(),
            h[:3].mean() - h[6:11].mean(),
            h[56:60].mean() - h[-4:].mean(),
        ]
    )


def stripe(a):
    z = a[584:, 754:769].astype(float).mean(2)
    x = z.mean(0)
    r = z.sum(1)
    return {
        "gaps": int(np.sum(r < 0.45 * np.median(r))),
        "cv": r.std() / r.mean(),
        "minimum": r.min() / np.median(r),
        "integral": r.mean(),
        "width": x.sum() ** 2 / (x**2).sum(),
    }


def cameras(root):
    return {s: image(root / f"round128/cycles/{SCENE}_{s}.f32") for s in SEEDS}


def measure(ims, truth, label, s, film, orig):
    pair = []
    patch = film[WINDOW].astype(float)
    t = truth.mean(0)
    raw = orig[WINDOW].astype(float)
    rel = base(patch) / base(t)
    flat = smooth(patch.mean(2), 2)[9:56, 11:40]
    r = stripe(film)
    c = stripe(ims[s])
    cross = []
    src = film.astype(float)
    for stamp in SEEDS:
        bias, err = stat(src, ims[stamp].astype(float))
        cross.append(
            {
                "mode": label,
                "seed": s,
                "target": stamp,
                "bias": bias,
                "nrmse": err,
                "ok": abs(bias) <= 2 and err <= 6,
            }
        )
    for rid, reference in zip(IDS, truth, strict=True):
        bias, err = stat(patch, reference)
        cb = stat(blocks(ims[s][WINDOW].astype(float)), blocks(reference))[1]
        nb = stat(blocks(patch), blocks(reference))[1]
        pair.append(
            {
                "mode": label,
                "seed": s,
                "target": rid,
                "neo_error": nb,
                "cy_error": cb,
                "raw_error": stat(blocks(raw), blocks(reference))[1],
                "bias": bias,
                "raw_bias": stat(raw, reference)[0],
                "err": err,
                "ok": abs(bias) <= 2 and nb <= cb,
            }
        )
    diff = stat(patch, raw)[0]
    edge_ok = (
        r["gaps"] <= c["gaps"]
        and r["cv"] <= 0.16
        and 0.75 <= r["width"] / c["width"] <= 1.25
    )
    shape_ok = bool(((rel >= 0.70) & (rel <= 1.30)).all())
    row = {
        "mode": label,
        "seed": s,
        "linear": max(q["nrmse"] for q in cross),
        "energy": max(abs(q["bias"]) for q in cross),
        "block": stat(blocks(patch), blocks(t))[1],
        "cy_block": stat(blocks(ims[s][WINDOW].astype(float)), blocks(t))[1],
        "flat_cv": flat.std() / flat.mean(),
        "mean_max": max(abs(q["bias"]) for q in pair),
        "self": diff,
        "raw_block": stat(blocks(raw), blocks(t))[1],
        **dict(zip(("left", "right", "top", "bottom"), rel, strict=True)),
        **r,
        "rim_ratio": r["integral"] / c["integral"],
        "cy_gaps": c["gaps"],
        "cy_cv": c["cv"],
        "width_ratio": r["width"] / c["width"],
        "shape_ok": shape_ok,
        "edge_ok": edge_ok,
        "full_ok": all(q["ok"] for q in cross),
        "local_ok": all(q["ok"] for q in pair) and abs(diff) <= 2,
    }
    row["ok"] = all(row[k] for k in ["shape_ok", "edge_ok", "full_ok", "local_ok"])
    return row, cross, pair


def scores(root, n):
    d = root / f"round{n}"
    truth = refs(root)
    ims = cameras(root)
    rows = []
    crosses = []
    pairs = []
    jobs = [(f"refT32_{s}", root / "round128") for s in SEEDS]
    if n >= 148:
        jobs += [(j["mode"], d) for j in load(d / "batch.json")["jobs"]]
    for mode, p in jobs:
        label, seed = mode.rsplit("_", 1)
        loc = p / SCENE / mode
        if not (loc / "actual.json").exists() or (loc / "invalid.json").exists():
            continue
        r, c, b = measure(
            ims,
            truth,
            label,
            int(seed),
            image(loc / "linear.f32"),
            image(loc / "linear.raw"),
        )
        r["ms"] = np.median(load(loc / "actual.json")["ms"])
        rows.append(r)
        crosses += c
        pairs += b
        print(
            label,
            seed,
            *(
                round(r[k], 3)
                for k in [
                    "linear",
                    "energy",
                    "block",
                    "raw_block",
                    "self",
                    "mean_max",
                    "flat_cv",
                    "gaps",
                    "cv",
                    "width_ratio",
                    "rim_ratio",
                ]
            ),
            r["shape_ok"],
            r["ok"],
        )
    save(d / "detail.csv", rows)
    save(d / "cross_full.csv", crosses)
    save(d / "cross_base.csv", pairs)


if __name__ == "__main__":
    scores(Path(sys.argv[1]).resolve(), int(sys.argv[2]))
