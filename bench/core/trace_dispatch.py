"""One serial comparison of fused hardware queries with equal sampling settings."""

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
from trace_independent import plan as selection

SNAPSHOT = "f14fd19122df"
EXE = pm.work / "v105/gpu_bench"
UNIT = pm.work / "v105/metal_budget_tests"


def plan(root):
    chosen = selection(root)
    seed_job = next(
        j for j in chosen["jobs"] if j["mode"].startswith(chosen["primary"] + "_")
    )
    opt = seed_job["settings"]
    assert (
        opt["NB_CORE_SORT"] == "0"
        and opt["NB_CORE_MATERIALS"] == "1"
        and opt["NB_CORE_PLANE_STOP"] in ("4", "8")
    )
    # R101's reciprocal curves slowed down all three seeds. Keep a
    # same-build control, but isolate each dispatch change without them.
    assert chosen["primary"] == "refPace128" and "NB_CORE_CURVES" not in opt
    join = {**opt, "NB_CORE_JOIN_CHECK": "1"}
    arms = [
        ("refSplit", opt),
        ("refCurve", {**opt, "NB_CORE_CURVES": "1"}),
        ("refJoin", join),
    ]
    view = {**join, "NB_CORE_AGX_FLOOR": "1"}
    arms.append(("refView", view))
    arms += [
        (name, {**view, "NB_CORE_INLINE_OPAQUE": str(k)})
        for k, name in enumerate(("refHit", "refShadow", "refAll"), 1)
    ]
    jobs = []
    for i, s in enumerate(pm.seeds):
        for mode, flags in arms[:: (-1) ** i]:
            jobs.append(
                {
                    **seed_job,
                    "settings": flags,
                    "mode": f"{mode}_{s}",
                    "seed": s,
                    "program": str(EXE),
                }
            )
    return {
        "jobs": jobs,
        "tests": pm.digest(UNIT),
        "sha": pm.digest(EXE),
        "snapshot": SNAPSHOT,
        "primary": "refAll",
        "selected": chosen["primary"],
        "source": chosen["source"],
    }


def main(root, op, n):
    assert n == 103 and gate.R6
    d = root / "round103"
    native = root / "physics-r6" / SNAPSHOT
    if op == "run":
        d.mkdir(exist_ok=True, parents=True)
        assert not any(
            p.exists()
            for p in (d / "batch.json", d / "lease.json", native / "lease.json")
        )
        (info,) = load(native / "manifest.json")
        assert (
            info["revision"].startswith(SNAPSHOT)
            and not (native / info["binary"]).exists()
        )
        dump(d / "batch.json", plan(root))
        mb.quiet.MAX_JOB_SECONDS = 270
        mb.batch(d, str(root), "worker", str(n), "--r6")
        shutil.copyfile(d / "lease.json", native / "lease.json")
        gate.main(root, "score", SNAPSHOT)
    elif op == "worker":
        mb.locked()
        batch = load(d / "batch.json")
        assert batch == plan(root)
        here = Path.cwd()
        try:
            gate.main(root, "worker", SNAPSHOT)
        finally:
            os.chdir(here)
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
            assert j["scene"] == SAFE[0]
            rec = execute(d, **{**j, "program": Path(j["program"])})
            assert not rec["drift"] and rec["device"] == "metal"
            log = (d / j["scene"] / j["mode"] / "gpu.log").read_text()
            check(j, log)
    else:
        raise ValueError(op)


def check(j, log):
    mode = j["settings"].get("NB_CORE_INLINE_OPAQUE")
    assert re.findall(r"nb: in-shade opaque mode=(\d+)", log) == (
        [mode] * 4 if mode else []
    )
    frames = log.split("hb: metal wf")[1:]
    assert len(frames) == 4
    for frame in frames:
        n = len(re.findall(r"nb: active \d+/921600 after \d+", frame))
        joined = "NB_CORE_JOIN_CHECK" in j["settings"]
        assert re.findall(r"nb: adaptive checks appended=(\d+)", frame) == (
            [str(n)] if joined else []
        )
        tiles = int(re.search(r"nb: trace tiles=(\d+)", frame)[1])
        commands = int(re.search(r"nb: commands n=(\d+)", frame)[1])
        assert commands == tiles + (0 if joined else n)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), sys.argv[2], int(sys.argv[3]))
