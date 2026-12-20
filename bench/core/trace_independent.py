"""Never rank by confirmation images. Freeze the fastest margin-qualified R101 arm before rendering."""

import sys
from pathlib import Path

import metal_batch as mb
import product_metal as pm
import trace_adaptive as ta
from physics_r2_report import read
from product_linear import load
from trace_breakdown import SAFE, dump, execute
from trace_planes import plan as training
from trace_products import FRESH
from trace_sparse import SEEDS as PERFUME

SC = SAFE[0]
SEEDS = (1571, 5657, 13859)


def reference(root):
    spec = ta.config(root)
    case = spec["cases"][f"{SC}_{pm.seeds[0]}"]
    spec["cases"] = {f"{SC}_{s}": {**case, "seed": s} for s in SEEDS}
    return spec


def plan(root):
    train = root / "round101"
    manifest = load(train / "batch.json")
    assert manifest == training(101)
    assert set(SEEDS).isdisjoint((*pm.seeds, *PERFUME, *FRESH))
    assert 0 < load(train / "lease.json")["seconds"] < 300
    rows = read(train / "speed.csv")
    viable = [
        x
        for x in rows
        if x["qualified"] == "True"
        and float(x["worst_pct"]) <= 5.6
        and float(x["worst_bias_pct"]) <= 1.5
        and x["mode"] != "refBase96"
    ]
    primary = min(viable, key=lambda r: float(r["ms"]))
    modes = [primary["mode"], "refBase96"]
    jobs = []
    for i, s in enumerate(SEEDS):
        for mode in modes[:: (-1) ** i]:
            matches = [
                j for j in manifest["jobs"] if j["mode"].rsplit("_", 1)[0] == mode
            ]
            assert sorted(j["seed"] for j in matches) == sorted(pm.seeds)
            assert all(
                j["settings"] == matches[0]["settings"]
                and j["spp"] == matches[0]["spp"]
                for j in matches
            )
            jobs.append({**matches[0], "mode": f"{mode}_{s}", "seed": s})
    return {
        **manifest,
        "jobs": jobs,
        "primary": modes[0],
        "source": pm.digest(train / "speed.csv"),
    }


def main(root, op, n):
    assert n == 102
    d = root / f"round{n}"
    c = d / "cycles"
    spec = reference(root)
    if op == "run":
        assert not (d / "batch.json").exists() and not (d / "lease.json").exists()
        batch = plan(root)
        c.mkdir(parents=True)
        dump(c / "plan.json", spec)
        (c / "cycles128.py").write_text(pm.blender_script())
        dump(d / "batch.json", batch)
        mb.quiet.MAX_JOB_SECONDS = 225
        mb.batch(d, str(root), "worker", str(n))
    elif op == "worker":
        mb.locked()
        batch = load(d / "batch.json")
        assert batch == plan(root)
        assert (
            load(c / "plan.json") == spec
            and (c / "cycles128.py").read_text() == pm.blender_script()
        )
        import os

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
            r = execute(d, **{**j, "program": Path(j["program"])})
            assert r["device"] == "metal" and not r["drift"] and not any(r["limits"])
    else:
        raise ValueError(op)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), sys.argv[2], int(sys.argv[3]))
