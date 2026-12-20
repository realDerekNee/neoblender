"""Confirm one margin-qualified dispatch change with new paired Cycles renders."""

import os
import sys
from pathlib import Path

import metal_batch as mb
import product_metal as pm
import trace_adaptive as ta
import trace_dispatch as dispatch
import trace_independent as previous
from physics_r2_report import read
from product_linear import load
from trace_breakdown import dump, execute

SEEDS = (7127, 11939, 29017)
TRIM = (3041, 18427, 44119)


def reference(root, n=104):
    seeds = TRIM if n == 105 else SEEDS
    sc = previous.SC
    spec = ta.config(root)
    case = spec["cases"][f"{sc}_{pm.seeds[0]}"]
    spec["cases"] = {f"{sc}_{s}": {**case, "seed": s} for s in seeds}
    return spec


def plan(root, n=104):
    if n == 105:
        return trim_plan(root)
    assert n == 104
    d = root / "round103"
    assert 0 < load(d / "lease.json")["seconds"] < 270
    training = load(d / "batch.json")
    assert training == dispatch.plan(root)
    eligible = []
    assert not set(SEEDS).intersection(
        (*previous.SEEDS, *pm.seeds, *previous.FRESH, *previous.PERFUME)
    )
    rows = read(d / "speed.csv")
    (split,) = [r for r in rows if r["mode"] == "refSplit"]
    for row in rows:
        if row["mode"] not in ("refJoin", "refView", "refHit", "refShadow", "refAll"):
            continue
        if (
            row["qualified"] != "True"
            or float(row["worst_pct"]) > 5.60
            or float(row["worst_bias_pct"]) > 1.50
        ):
            continue
        if float(row["ms"]) < float(split["ms"]):
            eligible.append(row)
    if not eligible:
        raise ValueError("No faster eligible scheduling variant")
    selected = min(eligible, key=lambda r: float(r["ms"]))["mode"]
    base, split, primary = [
        next(j for j in batch["jobs"] if j["mode"].startswith(name + "_"))
        for batch, name in [
            (previous.training(101), "refBase96"),
            (training, "refSplit"),
            (training, selected),
        ]
    ]
    assert all(
        k in primary["settings"] and primary["settings"][k] == v
        for k, v in split["settings"].items()
    )
    jobs = []
    order = [primary, split, base]
    for i, s in enumerate(SEEDS):
        for j in order[i:] + order[:i]:
            mode = j["mode"].rsplit("_", 1)[0]
            jobs.append(
                {**j, "seed": s, "mode": f"{mode}_{s}", "program": str(dispatch.EXE)}
            )
    return {
        **training,
        "jobs": jobs,
        "primary": selected,
        "source": pm.digest(d / "speed.csv"),
    }


def trim_plan(root):
    """A single threshold picked from the earlier CPU experiment, never tune on new seeds."""
    source = root / "round104"
    assert 0 < load(source / "lease.json")["seconds"] < 225
    prior = load(source / "batch.json")
    assert prior == plan(root, 104) and prior["primary"] == "refView"
    assert not set(TRIM).intersection(
        (*SEEDS, *previous.SEEDS, *pm.seeds, *previous.FRESH, *previous.PERFUME)
    )
    (current,) = [x for x in read(source / "speed.csv") if x["mode"] == "refView"]
    assert current["qualified"] == "True" and float(current["worst_pct"]) <= 5.6
    assert float(current["ms"]) > 115 or float(current["speed"]) < 10
    opt, base = [
        next(j for j in prior["jobs"] if j["mode"].startswith(tag + "_"))
        for tag in ("refView", "refBase96")
    ]
    assert opt["spp"] == 128 and opt["settings"]["NB_ADAPTIVE"] == "0.08"
    primary = {**opt, "settings": {**opt["settings"], "NB_ADAPTIVE": "0.09"}}
    arms = [("refTrim", primary), ("refView", opt), ("refBase96", base)]
    jobs = []
    for i, s in enumerate(TRIM):
        for mode, job in arms[i:] + arms[:i]:
            jobs.append({**job, "seed": s, "mode": f"{mode}_{s}"})
    return {
        **prior,
        "jobs": jobs,
        "primary": "refTrim",
        "source": pm.digest(source / "speed.csv"),
    }


def main(root, op, n):
    assert n in (104, 105)
    d = root / f"round{n}"
    c = d / "cycles"
    spec = reference(root, n)
    if op == "run":
        assert not (d / "batch.json").exists() and not (d / "lease.json").exists()
        batch = plan(root, n)
        c.mkdir(parents=True)
        dump(c / "plan.json", spec)
        (c / "cycles128.py").write_text(pm.blender_script())
        dump(d / "batch.json", batch)
        mb.quiet.MAX_JOB_SECONDS = 225
        mb.batch(d, str(root), "worker", str(n))
    elif op == "worker":
        mb.locked()
        batch = load(d / "batch.json")
        assert batch == plan(root, n)
        assert (
            load(c / "plan.json") == spec
            and (c / "cycles128.py").read_text() == pm.blender_script()
        )
        mb.run_child(
            [
                mb.BLENDER,
                "--background",
                "--factory-startup",
                "--python-exit-code",
                "2",
                "--python",
                str(c / "cycles128.py"),
                "--",
                str(c / "plan.json"),
            ],
            os.environ,
            c / "blender.log",
        )
        ta.tc.verify(c, spec)
        for j in batch["jobs"]:
            result = execute(d, **{**j, "program": dispatch.EXE})
            assert (
                result["device"] == "metal"
                and not result["drift"]
                and not any(result["limits"])
            )
            dispatch.check(j, (d / j["scene"] / j["mode"] / "gpu.log").read_text())
    else:
        raise ValueError(op)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), sys.argv[2], int(sys.argv[3]))
