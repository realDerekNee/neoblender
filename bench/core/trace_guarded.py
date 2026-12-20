"""Validate the native R6 snapshot, two Metal masks, and measured allocation variants in one FIFO turn."""

import os
import re
import shutil
import sys
from pathlib import Path

import metal_batch as mb
import product_metal as pm
import trace_gate as gate
from product_linear import load
from trace_breakdown import SAFE, dump, execute
from trace_products import TILED

SNAPSHOT = "0454b88a1c6e"
EXE = pm.work / "v94/gpu_bench"
UNIT = pm.work / "v94/metal_budget_tests"


def variants(scene):
    phone = scene == SAFE[0]

    def arm(name, cap, threshold=0.09, *, match=False, roi=64, joint=True, guard=True):
        flags = {
            **TILED["one16"],
            "NB_CORE_LOW_AUX": "1",
            "NB_CORE_ROI": str(roi),
            "NB_CORE_CHECK_EARLY": "1",
            "NB_CORE_TILE_ADAPT": "1",
            "NB_PHYSICS_REFERENCE": str(int(match)),
            "NB_ADAPTIVE": str(threshold),
            "NB_CORE_TRACE_PATHS": "262144" if phone else "98304",
            "DENOISE": "1",
        }
        if phone:
            if joint:
                flags.update(NB_CORE_AUX="packed", NB_CORE_NET="joint")
            if guard:
                flags.update(NB_ADAPTIVE_MIN="1", NB_CORE_NEIGHBOR="1")
            else:
                flags["NB_ADAPTIVE_MIN"] = "4"
        else:
            flags.update(NB_CORE_GUIDE_HDR="1", NB_ADAPTIVE_MIN="4")
            if guard:
                flags["NB_CORE_GLASS_MIN"] = "8"
            else:
                flags["NB_ADAPTIVE_MIN"] = "8"
        return (("ref" if match else "") + name, cap, flags)

    if phone:
        return [
            arm("control", 96, guard=False),
            arm("a", 96, joint=False),
            arm("wide", 96, roi=32),
            arm("n", 80),
            arm("n", 96),
            arm("n10s", 96, 0.10),
            arm("n", 80, match=True),
            arm("n", 96, match=True),
        ]
    return [
        arm("control", 96, 0.05, guard=False),
        arm("wide", 96, 0.05, roi=32),
        arm("span", 80, 0.05),
        arm("span", 96, 0.05),
        arm("span7s", 96, 0.075),
        arm("span", 80, 0.05, match=True),
        arm("span", 96, 0.05, match=True),
        arm("span7s", 96, 0.075, match=True),
    ]


def plan(n):
    assert n == 93
    jobs = []
    for pos, seed in enumerate(pm.seeds):
        for scene in SAFE[:: (-1) ** pos]:
            for name, spp, opts in variants(scene)[:: (-1) ** pos]:
                jobs.append(
                    {
                        "scene": scene,
                        "mode": f"{name}{spp}_{seed}",
                        "settings": opts,
                        "w": 1280,
                        "spp": spp,
                        "seed": seed,
                        "program": str(EXE),
                        "runs": 4,
                        "raw": True,
                    }
                )
    assert len({(j["scene"], j["mode"]) for j in jobs}) == len(jobs)
    assert all(
        j["settings"].get("NB_RENDER_CORE", "1") == "1" and j["spp"] <= 96 for j in jobs
    )
    return {
        "sha": pm.digest(EXE),
        "tests": pm.digest(UNIT),
        "jobs": jobs,
        "snapshot": SNAPSHOT,
    }


def main(root, op, n):
    assert gate.R6 and n == 93
    d = root / f"round{n}"
    native = root / "physics-r6" / SNAPSHOT
    if op == "run":
        d.mkdir(parents=True, exist_ok=True)
        assert not (d / "batch.json").exists() and not (d / "lease.json").exists()
        assert not (native / "lease.json").exists()
        (info,) = load(native / "manifest.json")
        assert (
            info["revision"].startswith(SNAPSHOT)
            and not (native / info["binary"]).exists()
        )
        dump(d / "batch.json", plan(n))
        mb.quiet.MAX_JOB_SECONDS = 300
        mb.batch(d, str(root), "worker", str(n), "--r6")
        # The acceptance probes belong to this same validation batch. Keep
        # the exact shared receipt, never attribute the whole cost to them.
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
        for j in batch["jobs"]:
            r = execute(d, **{**j, "program": Path(j["program"])})
            assert r["device"] == "metal" and r["drift"] == 0
    else:
        raise ValueError(op)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), sys.argv[2], int(sys.argv[3]))
