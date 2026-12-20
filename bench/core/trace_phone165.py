"""Retire the old two-noisy-frame price and validate independent seeds under one FIFO."""

import os
import sys
import time
from pathlib import Path
from statistics import median

from physics_r2_report import read
from trace_pair162 import EXE
from trace_port161 import SCENE, cycles, dump, load, mb, pm, run_one, tc
from trace_product166 import observed
from trace_score161 import parse, q, save

FRESH = (12203, 27127, 51239)
GRID = [(80, "0.085"), (80, "0.055"), (128, "0.020")] + [
    (cap, t) for cap in (96, 112, 128) for t in ("0.085", "0.055")
]


def label(cap, t):
    return f"cap{cap}e{t[-3:]}"


HOLD = (15601, 35569, 60251)
FROZEN = [(80, "0.085"), (112, "0.055"), (128, "0.055"), (128, "0.020")]


def plan(root, n=165):
    seeds, grid = (FRESH, GRID) if n == 165 else (HOLD, FROZEN)
    base = root / "round161"
    spec = load(base / "batch.json")
    old = load(root / "round162/timed-build.json")
    assert pm.digest(EXE) == old["executable"]
    prev = next(r for r in spec["specs"] if r["label"] == "core-fast-365")
    assert set(seeds).isdisjoint([j["seed"] for j in spec["specs"]])
    assert pm.digest(Path(prev["source"])) == spec["input"]
    controls = spec["cycles"]
    ctl = next(iter(controls["cases"].values()))
    common = load(base / "common.json")
    assert ctl["blend_sha256"] == common["blend"] == pm.digest(Path(ctl["blend"]))
    controls["cases"] = {f"{SCENE}_{s}": ctl | {"seed": s} for s in seeds}
    jobs = []
    for i, s in enumerate(seeds):
        for cap, t in grid[3 * i :] + grid[: 3 * i]:
            jobs.append(
                prev
                | {
                    "label": label(cap, t) + "-" + str(s),
                    "flags": prev["flags"]
                    | {
                        "NB_ADAPTIVE": t,
                        "NB_CORE_SOBOL4": "0",
                        "NB_CORE_REFLECT_SUPPORT": "0",
                        "SEED": str(s),
                    },
                    "seed": s,
                    "spp": cap,
                    "program": str(EXE),
                }
            )
    return {
        "build": old,
        "cycles": controls,
        "jobs": jobs,
        "common": common["linear"],
        "app": spec["input"],
        "rule": pm.digest(Path(q.__file__)),
    }


def worker(d, p):
    assert pm.digest(d.parent / "round161/common.npy") == p["common"]
    cycles(d / "cycles", p["cycles"])
    for j in p["jobs"]:
        a = run_one(d, j)
        assert len(a["limits"]) == 4
    dump(d / "completed.json", {"owner": os.getppid(), "time": time.time_ns()})


def supplement(root, ticket, n=165):
    d = root / f"round{n}"
    mb.locked()
    p = plan(root, n)
    assert load(d / "validation.json") == p
    assert not (d / "ticket.json").exists()
    dump(
        d / "ticket.json",
        {"from": str(ticket), "owner": os.getppid(), "start": time.time_ns()},
    )
    observed(d, p, worker)


def old(root, ref):
    d = root / "round125"
    rows = [
        v
        for v in read(root.parent / "integrated/r13/core-recheck.csv")
        if v["round"] == "125" and v["mode"] == "ref80e085"
    ]
    assert len(rows) == 3
    out = []
    for r in rows:
        s = int(r["seed"])
        x = d / f"phone_dark/ref80e085_{s}/linear.f32"
        y = d / f"cycles/phone_dark_{s}.f32"
        assert pm.digest(x) == r["neo_sha"] and pm.digest(y) == r["cy_sha"]
        a, b = [q.score(q.load(p, ref.shape), ref) for p in (x, y)]
        assert (
            abs(a["noise_pct"] - float(r["neo_noise"])) < 1e-7
            and abs(b["noise_pct"] - float(r["cy_noise"])) < 1e-7
        )
        out.append(
            {
                "seed": s,
                "neo": a["noise_pct"],
                "cycles": b["noise_pct"],
                "bias": a["bias_pct"],
                "rgb": a["worst_pct"],
                "passes": q.passes(a, b),
                "sha": r["neo_sha"],
                "control_sha": r["cy_sha"],
            }
        )
    save(root / "round165/r125.csv", out)


def score(root, p, n=165):
    seeds, grid = (FRESH, GRID) if n == 165 else (HOLD, FROZEN)
    d = root / f"round{n}"
    info = load(d / "ticket.json")
    lease = load(Path(info["from"]) / "lease.json")
    obs = load(d / "observer.json")
    stop = load(d / "completed.json")
    assert lease["holder"] == info["owner"] == obs["owner"] == stop["owner"]
    assert info["start"] < stop["time"] <= lease["end_ns"]
    if not (d / "lease.json").exists():
        dump(d / "lease.json", lease)
    ref = q.load(root / "round161/common.npy")
    controls = tc.verify(d / "cycles", p["cycles"])
    results = {r["name"]: r for r in parse(d)}
    assert len(results) == len(p["jobs"])

    def entry(tag, seed, cap, f, ms):
        return {
            "tag": tag,
            "seed": seed,
            "cap": cap,
            "owner": info["owner"],
            "clean": obs["clean"],
            "reference": p["common"],
            "scene": SCENE,
            "head": p["build"]["source"],
            "row": {"warm_ms": ms},
            "sha": pm.digest(f),
            "linear": q.score(q.load(f, ref.shape), ref),
        }

    ctrl = [
        entry(
            "cycles",
            s,
            128,
            d / f"cycles/{SCENE}_{s}.f32",
            median(controls[f"{SCENE}_{s}"]["ms"]),
        )
        for s in seeds
    ]
    rows = ctrl.copy()
    cm = median(r["row"]["warm_ms"] for r in ctrl)
    table = []
    for cap, t in grid:
        tag = label(cap, t)
        per = []
        items = []
        for s in seeds:
            name = tag + "-" + str(s)
            r = results[name]
            items.append(r)
            f = d / name
            rec = load(f / "receipt.json")
            a = load(f / "actual.json")
            assert rec["sha"] == p["build"]["executable"] and rec["input"] == p["app"]
            assert int(rec["flags"]["SEED"]) == s and rec["flags"]["NB_ADAPTIVE"] == t
            assert a["spp"] == cap and len(a["limits"]) == 4
            item = entry(tag, s, cap, f / "linear.f32", r["ms"])
            if a["drift"]:
                item["clean"] = False
            per.append(item)
        rows.extend(per)
        checks = [q.time_of(per, seeds, c) for c in ctrl]
        med = median(r["ms"] for r in items)
        assert all(k is None or k == med for k in checks)
        table.append(
            {
                "tag": tag,
                "spp": cap,
                "t": t,
                "drift": max(int(r["drift"]) for r in items),
                "effective": median(r["spp"] for r in items),
                "ms": med,
                "trace": median(r["trace"] for r in items),
                "den": median(r["den"] for r in items),
                "cy_ms": cm,
                "noise": max(r["linear"]["noise_pct"] for r in per),
                "target": min(r["linear"]["noise_pct"] for r in ctrl),
                "bias": max(abs(r["linear"]["bias_pct"]) for r in per),
                "rgb": max(r["linear"]["worst_pct"] for r in per),
                "same": sum(
                    q.passes(x["linear"], y["linear"])
                    for x, y in zip(per, ctrl, strict=True)
                ),
                "cross": sum(
                    q.passes(x["linear"], y["linear"]) for x in per for y in ctrl
                ),
                "speed": cm / med if all(checks) else "",
            }
        )
    dump(d / "scores.json", rows)
    save(d / "exact.csv", table)
    save(
        d / "quality.csv",
        [
            {
                "tag": r["tag"],
                "seed": r["seed"],
                "ms": r["row"]["warm_ms"],
                **r["linear"],
            }
            for r in rows
        ],
    )


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    op = sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 165
    assert n in (165, 167)
    d = root / f"round{n}"
    p = plan(root, n)
    if op == "prepare":
        old(root, q.load(root / "round161/common.npy"))
        if not (d / "validation.json").exists():
            dump(d / "validation.json", p)
    assert load(d / "validation.json") == p
    if op == "score":
        score(root, p, n)
    elif op == "run":
        mb.quiet.MAX_JOB_SECONDS = 182
        mb.batch(d, str(root), "worker", str(n))
    elif op == "worker":
        supplement(root, d, n)
