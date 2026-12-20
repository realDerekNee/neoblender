"""Archived R96 manifest. Shared Metal execution was retired on the first device recovery."""

import product_metal as pm
import trace_adaptive as ta
from trace_breakdown import SAFE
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


if __name__ == "__main__":
    raise SystemExit(
        "R96 discarded after device recovery. Use trace_sparse_report.py offline."
    )
