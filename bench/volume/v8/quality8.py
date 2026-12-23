"""Symmetric AgX convergence using two independent reference halves.
Read-only for the 13 development frames. Holdouts are excluded by construction.
"""

from session8 import base, saved
from pathlib import Path
from references import frames, names, root, key
from measure import measured, digest
from score import metrics, pixels
from evidence import table, load
from peaks import pair, peaks
from inspect_stages import glass
import numpy as np
import sys, json, csv, collections, os
from functools import lru_cache

fields = ("psnr", "ssim", "detail")
cache = base / "scores"
cache.mkdir(exist_ok=True)
prev = base.parent / "vol7"


def metric(p, ref):
    k = cache / (digest(p) + "_" + digest(ref) + ".json")
    if not k.exists():
        tmp = k.with_suffix(f".tmp{os.getpid()}")
        tmp.write_text(json.dumps(metrics(pixels(p), pixels(ref))))
        tmp.replace(k)
    return json.loads(k.read_text())


def assess(n, i, p):
    assert n in names and i in frames
    d = root / "hero" / key(n, i)
    a, b = d / "reference-1024.png", d / "holdout.png"
    full = d / "reference-2048.png"
    result = measured(n, i, p)
    for t, ref, other in (("A", a, b), ("B", b, a)):
        q = metric(p, ref)
        cut = metric(other, ref)
        result.update({f"{t}_{k}": q[k] for k in q})
        result.update({f"floor_{t}_{k}": cut[k] for k in cut})
    for k in fields:
        result["margin_" + k] = round(
            min(result[t + "_" + k] - result["floor_" + t + "_" + k] for t in "AB"), 6
        )
    result["numeric"] = all(result["margin_" + k] >= 0 for k in fields)
    result.update(glints="", ref_glints="", matches="", repeatable="", repeat_matches="")
    if (n, i) in glass:
        box = glass[n, i]
        l, r, f, pred = [peaks(j, box) for j in (a, b, full, p)]
        m = pair(l, r, 1)
        repeated = (l[m[:, 0]] + r[m[:, 1]]) * 0.5
        result.update(
            glints=len(pred),
            ref_glints=len(f),
            matches=len(pair(pred, f, 1)),
            repeatable=len(repeated),
            repeat_matches=len(pair(pred, repeated, 1)),
        )
    return result


def readings(d):
    f = d / "ladder/raw.jsonl"
    for x in load(f) if f.exists() else ():
        n, i = x["scene"], x["frame"]
        q = round(x["threshold"] * 10000)
        if d != prev or "indirect" in x:
            assert (x["indirect"], x["blur"], x["glossy"]) == (10, 1, 4)
        assert x["adaptive"] and x["minimum"] == 8 and x["quality"] == "HIGH" and x["prefilter"] == "ACCURATE"
        assert x["denoiser"] == "OPENIMAGEDENOISE" and x["passes"] == "RGB_ALBEDO_NORMAL"
        yield n, i, "cycles", str(x["max_spp"]) + "-" + str(q), Path(x["path"]), x["render_s"], x["png_s"], x[
            "first"
        ]
    for cost in sorted(list(d.glob("*/study/*/cost.jsonl")) + list(d.glob("*/take/*/cost.jsonl"))):
        n = cost.parent.name
        if n not in names:
            continue
        for x in load(cost):
            i = int(x["name"]) + 1
            label = cost.parents[2].name + ("-take" if cost.parents[1].name == "take" else "")
            yield n, i, "neo", label, cost.parent / (x["name"] + ".png"), x["total"] / 1000, x[
                "png"
            ] / 1000, x["first"]


def evaluate(runs, out):
    rows = []
    for n, i, engine, preset, p, t, t_png, cold in runs:
        if i not in frames:
            continue
        q = assess(n, i, p)
        r = dict(
            scene=n, frame=i, engine=engine, setting=preset, time_s=t, png_s=t_png, first=cold, path=p, **q
        )
        rows.append(r)
        print(
            n,
            i,
            engine,
            preset,
            round(t, 3),
            q["numeric"],
            *[q["margin_" + k] for k in fields],
            q["glints"],
            q["repeat_matches"],
            flush=True,
        )
        if len(rows) % 10 == 0:
            table(out, rows)
    if rows:
        table(out, rows)


if __name__ == "__main__":
    if "prior" in sys.argv:
        evaluate((r for r in readings(prev) if r[2] == "cycles"), base / "prior-screen.csv")
    else:
        evaluate(readings(base), base / "scores.csv")
