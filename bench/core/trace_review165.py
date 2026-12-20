"""Decompose the Spring proxy regression and verify layer quadrature on directional tables."""

import re
import sys
from pathlib import Path
from statistics import median

import numpy as np
from physics_r2_report import read
from trace_closeup import stat
from trace_pair162 import SEEDS, dump, load, pm
from trace_score161 import parse, q, save


def archived_rr(root):
    d = root / "round162"
    rows = []
    for n in (153, 158, 159, 160):
        src = root / f"round{n}"
        for t in read(src / "cases.csv"):
            if t["scene"] != "spring" or t["mode"] not in ("base", "early", "end"):
                continue
            f = src / "spring" / Path(t["path"]).stem
            log = (f / "gpu.log").read_text()
            assert "tris 988856 (transparent 0, vol false" in log
            assert ("benchmark early_termination=true" in log) == (t["mode"] == "early")
            r = load(f / "actual.json")
            assert r["path_limits"][0] == 3
            gpu = list(map(float, re.findall(r"gpu kernel\s+([\d.]+)", log)))
            cmds = list(map(int, re.findall(r"commands n=(\d+)", log)))
            assert len(gpu) == len(cmds) == 5
            for i in (1, 2, 3):
                ms = r["ms"][i]
                tr = r["trace_ms"][i]
                dn = r["denoise_ms"][i]
                rows.append(
                    {
                        "round": n,
                        "seed": int(t["seed"]),
                        "mode": t["mode"],
                        "frame": i,
                        "ms": ms,
                        "trace": tr,
                        "gpu": gpu[i],
                        "commands": cmds[i],
                        "trace_other": tr - gpu[i],
                        "denoise": dn,
                        "other": ms - tr - dn,
                        "chosen": int(ms == median(r["ms"][1:4])),
                        "hash": t["sha"],
                    }
                )
    save(d / "rr-archive.csv", rows)
    src = pm.work / "prepared-149/spring-surface/scene.json"
    meta = load(src)
    assert meta["bounces"] == 3
    assert not any(
        "detail_mix" in m or "sheen" in m for m in meta["materials"].values()
    )
    (a, b) = sorted(
        [r for r in rows if r["round"] == 158 and r["chosen"]], key=lambda r: r["mode"]
    )
    assert a["hash"] == b["hash"]
    delta = {
        name: b[name] - a[name]
        for name in ["ms", "trace", "gpu", "trace_other", "denoise", "other"]
    }
    assert (
        abs(
            delta["ms"]
            - sum(delta[k] for k in ("gpu", "trace_other", "denoise", "other"))
        )
        < 1e-10
    )
    d0 = median(
        x["ms"]
        for x in rows
        if x["round"] == 153 and x["chosen"] and x["mode"] != "early"
    )
    first = next(
        x["ms"]
        for x in rows
        if x["round"] == 153 and x["chosen"] and x["mode"] == "early"
    )
    dump(
        d / "rr-summary.json",
        {
            "order": ["early", "base"],
            "previous": first - d0,
            "surface": pm.digest(src),
            "deltas": delta,
            "geometry": "R158 reduced Spring only",
            "triangles": 988856,
        },
    )
    return delta


def analytical(d):
    # The quadrature uses 16 equal weights. Independent bounded tables
    # include a high-correlation case showing why separate means are unsafe.
    gen = np.random.default_rng(265196)
    n = 16384
    a, b = gen.uniform(size=(2, n, 16))
    w, entry, exit_a, exit_b, blocked, returned = gen.uniform(size=(6, n))
    w[::5] = 0
    b[1::5] = 0
    a[2::5] = 0
    entry[w == 0] = 1
    coat = w > 0
    has_spec = b.max(axis=1) > 0
    exit_a[~coat] = 0
    exit_b[~has_spec] = 0
    blocked[~has_spec] = returned[~has_spec] = 0
    top = 1 - w * exit_a
    joint = ((1 - w[:, None] * a) * b).sum(axis=1)
    shared = np.stack((a.sum(axis=1), joint), 1)
    cache = shared.copy()
    # Predict stale entries after a material or texture edit. The branch
    # must revert to the current quadrature if a contributing sum is absent.
    cache[::7, 0] = 0
    cache[::3, 1] = 0
    valid = ((~coat) | (cache[:, 0] > 0)) & ((~has_spec) | (cache[:, 1] > 0))
    used = np.where(valid[:, None], cache, shared)
    escaped = np.maximum(0, exit_b - w * blocked / top)
    mean = 1.0 - w * used[:, 0] / 16
    fixed = np.stack(
        [
            top / np.maximum(mean, 1e-6),
            top
            * (1 - escaped)
            / np.maximum(mean - used[:, 1] / 16 + w * returned, 1e-6),
            np.minimum(top, entry) / entry,
        ],
        1,
    )
    # Evaluate lower and upper integrals anew in independent sample order.
    direct = np.stack(
        [
            top / (1 - w * a.mean(1)),
            top
            * (1 - escaped)
            / np.maximum(
                1 - w * a.mean(1) - np.mean(b * (1 - w[:, None] * a), 1) + w * returned,
                1e-6,
            ),
            np.minimum(top, entry) / entry,
        ],
        1,
    )
    error = np.max(np.abs(fixed - direct))
    assert error < 1.0e-9
    assert np.allclose(used[has_spec, 1], shared[has_spec, 1])
    incorrect = np.mean(b, 1) - joint / 16
    assert incorrect.max() > 0.2 and incorrect.min() > -1.0e-8
    dump(
        d / "algebra.json",
        {
            "rows": n,
            "fallback": int((~valid).sum()),
            "max_error": float(error),
            "unweighted_gap": float(incorrect.max()),
        },
    )


def result(root):
    d = root / "round165"
    data = parse(d)
    assert len(data) == 9
    out = []
    ref = q.load(root / "round161/common.npy")
    for s in SEEDS:
        rows = [next(r for r in data if r["name"] == f"int-{arm}-{s}") for arm in "ABC"]
        assert len({load(d / r["name"] / "checked.json")["ticket"] for r in rows}) == 1
        ticket = Path(load(d / rows[0]["name"] / "checked.json")["ticket"])
        lease = load(ticket / "lease.json")
        x = [
            q.load(
                d / r["name"] / load(d / r["name"] / "actual.json")["film"], ref.shape
            )
            for r in rows
        ]
        for j, (r, im) in enumerate(zip(rows, x, strict=True)):
            p = d / r["name"]
            log = (p / "gpu.log").read_text()
            assert all(
                sum(map(int, limit)) == 0 for limit in load(p / "actual.json")["limits"]
            )
            # One material prepass for the shared scene, four draw selections.
            assert log.count("prepared reference layer means for 9 materials") == 1
            assert log.count("materials=true") == 4
            met = q.score(im, ref)
            out.append(
                {
                    "owner": lease["holder"],
                    "arm": "ABC"[j],
                    "seed": s,
                    **{
                        k: r[k]
                        for k in (
                            "spp",
                            "trace",
                            "gpu",
                            "ms",
                            "den",
                            "commands",
                            "gaps",
                        )
                    },
                    "delta_pct": 100 * (r["trace"] / rows[0]["trace"] - 1),
                    "sha": r["sha"],
                    "identical": r["sha"] == rows[0]["sha"],
                    "d_nee": stat(im, x[0])[1],
                    "peak": np.abs(im - x[0]).max(),
                    "noise": met["noise_pct"],
                    "bias": met["bias_pct"],
                    "rgb": met["worst_pct"],
                }
            )
    save(d / "compare.csv", out)
    for arm in "ABC":
        a = [i for i in out if i["arm"] == arm]
        print(
            arm,
            *[
                round(median(i[k] for i in a), 5)
                for k in ("trace", "gpu", "ms", "den", "delta_pct", "d_nee", "peak")
            ],
        )


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    if sys.argv[2] == "checks":
        print(archived_rr(root))
        analytical(root / "round165")
    else:
        result(root)
