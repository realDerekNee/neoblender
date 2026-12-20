"""Prespecified transmission test on new seeds. No repeat, fallback or post-selection."""

import os
import re
import shutil
import sys
from pathlib import Path

import metal_batch as mb
import product_metal as pm
import trace_adaptive as ta
import trace_gate as gate
from product_linear import load
from trace_breakdown import SAFE, dump, execute
from trace_guarded import variants
from trace_products import seed_set

SEEDS = (1877, 7937, 16381)
SNAPSHOT = "7fd4ca87ea36"
SC = SAFE[1]
EXE = pm.work / "v96/gpu_bench"
UNIT = pm.work / "v96/metal_budget_tests"
ARMS = [
    ("ref8", 8, 96, True),
    ("ref48", 48, 96, True),
    ("ref96", 96, 96, True),
    ("product48", 48, 96, False),
    ("ref48extra", 48, 112, True),
]


def reference(root):
    spec = ta.config(root)
    case = spec["cases"][f"{SC}_{pm.seeds[0]}"]
    spec["cases"] = {f"{SC}_{s}": {**case, "seed": s} for s in SEEDS}
    return spec


def plan(n):
    assert n == 96 and set(SEEDS).isdisjoint((*pm.seeds, *seed_set(79)))
    (base,) = [
        opt for name, spp, opt in variants(SC) if name == "refspan7s" and spp == 96
    ]
    assert (
        base["NB_CORE_GLASS_MIN"] == "8"
        and base["NB_CORE_TRACE_PATHS"] == "98304"
        and base["NB_CORE_GUIDE_HDR"] == "1"
    )
    jobs = []
    for i, s in enumerate(SEEDS):
        for mode, floor, cap, match in ARMS[:: (-1) ** i]:
            flags = {
                **base,
                "NB_PHYSICS_REFERENCE": str(int(match)),
                "NB_CORE_GLASS_MIN": str(floor),
            }
            assert (
                flags.get("NB_RENDER_CORE", "1") == "1"
                and flags.get("NB_CORE_PACK", "1") == "1"
            )
            jobs.append(
                {
                    "scene": SC,
                    "mode": f"{mode}_{s}",
                    "seed": s,
                    "program": str(EXE),
                    "w": 1280,
                    "spp": cap,
                    "runs": 4,
                    "raw": True,
                    "settings": flags,
                }
            )
    return {
        "sha": pm.digest(EXE),
        "tests": pm.digest(UNIT),
        "snapshot": SNAPSHOT,
        "jobs": jobs,
    }


def main(root, op, n):
    assert n == 96 and gate.R6
    d = root / "round96"
    c = d / "cycles"
    native = root / "physics-r6" / SNAPSHOT
    if op == "run":
        assert not (d / "batch.json").exists() and not (d / "lease.json").exists()
        (info,) = load(native / "manifest.json")
        assert (
            info["revision"].startswith(SNAPSHOT)
            and not (native / info["binary"]).exists()
        )
        assert not (native / "lease.json").exists()
        c.mkdir()
        dump(c / "plan.json", reference(root))
        (c / "cycles128.py").write_text(pm.blender_script())
        dump(d / "batch.json", plan(n))
        mb.quiet.MAX_JOB_SECONDS = 265
        mb.batch(d, str(root), "worker", str(n), "--r6")
        shutil.copyfile(d / "lease.json", native / "lease.json")
        gate.main(root, "score", SNAPSHOT)
    elif op == "worker":
        mb.locked()
        batch = load(d / "batch.json")
        assert batch == plan(n)
        here = Path.cwd()
        try:
            gate.main(root, "worker", SNAPSHOT)
        finally:
            os.chdir(here)
        mb.locked()
        log = mb.run_child(
            [
                str(UNIT),
                "--ignored",
                "--test-threads=1",
                "core_metal_budget_masks",
                "core_metal_focus_guards",
            ],
            {**os.environ, "NB_CORE_PACED": "1"},
            d / "masks.log",
        )
        assert re.search(r"test result: ok\. 2 passed; 0 failed;", log)
        spec = reference(root)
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
            r = execute(d, **{**j, "program": Path(j["program"])})
            assert r["device"] == "metal" and not any(r["limits"]) and r["drift"] == 0
    else:
        raise ValueError(op)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), sys.argv[2], int(sys.argv[3]))
