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
from trace_guarded import variants

SNAPSHOT = "23babcf7af55"
EXE = pm.work / "v101/gpu_bench"
UNIT = pm.work / "v101/metal_budget_tests"


def arms():
    (base,) = [
        opt for name, spp, opt in variants(SAFE[0]) if name == "refn" and spp == 96
    ]
    plane = {**base, "NB_ADAPTIVE": "0.08", "NB_CORE_PLANE_STOP": "4"}
    packed = {**plane, "NB_CORE_OPAQUE_BATCH": "1"}
    paced = {**packed, "NB_CORE_PACE_BUSY": "1"}
    material = {**paced, "NB_CORE_CURVES": "1"}
    return [
        ("refBase", 96, base),
        ("refPlane", 128, plane),
        ("refBatch", 128, packed),
        ("refPace", 128, paced),
        ("refMetal", 128, material),
        ("refSharp", 128, {**material, "NB_ADAPTIVE": "0.07"}),
        ("refShort", 112, {**material, "NB_ADAPTIVE": "0.085"}),
        (
            "refFine",
            128,
            {**material, "NB_CORE_PLANE_STOP": "8", "NB_ADAPTIVE": "0.07"},
        ),
        ("refLite", 96, {**material, "NB_ADAPTIVE": "0.07"}),
    ]


def plan(n):
    assert n == 101
    jobs = []
    for pos, seed in enumerate(pm.seeds):
        for scene in SAFE[:1]:
            for name, spp, opts in arms()[:: (-1) ** pos]:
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
        j["settings"].get("NB_RENDER_CORE", "1") == "1" and j["spp"] <= 128
        for j in jobs
    )
    return {
        "sha": pm.digest(EXE),
        "tests": pm.digest(UNIT),
        "jobs": jobs,
        "snapshot": SNAPSHOT,
    }


def main(root, op, n):
    assert gate.R6 and n == 101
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
            log = (d / j["scene"] / j["mode"] / "gpu.log").read_text()
            for k, label in [
                ("NB_CORE_CURVES", "nb: coated curve count="),
                ("NB_CORE_PACE_BUSY", "nb: serial active time"),
                ("NB_CORE_PLANE_STOP", "nb: plane samples="),
            ]:
                expected = 1 if k == "NB_CORE_CURVES" else 4
                assert log.count(label) == expected * int(k in j["settings"]), (
                    j["mode"],
                    k,
                    log.count(label),
                )
    else:
        raise ValueError(op)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), sys.argv[2], int(sys.argv[3]))
