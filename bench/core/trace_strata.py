"""Bounded, interleaved strict glass walks. Only the Metal candidate sees the scene."""

import shutil
import sys
from pathlib import Path

import metal_batch as mb
import product_metal as pm
import trace_strict_controls as controls
from product_linear import load
from trace_breakdown import dump, execute
from trace_glass_ab import SCENE, SEEDS
from trace_stable import validate

STRATA = {"nested": 2, "pair": 3, "soft": 4}


def plan(root, n):
    base = load(root / "round140/batch.json")
    jobs = []
    if n == 152:
        version = 154
        variants = [
            (
                k,
                {
                    "NB_CORE_GLASS_STRATA": k,
                    "NB_CORE_GLASS_WALK": "4",
                    "NB_CORE_GLASS_DETAIL": "1",
                },
            )
            for k in STRATA
        ]
    else:
        raise ValueError(n)
    executable = pm.work / f"v{version}/gpu_bench"
    for i, s in enumerate(SEEDS):
        j = next(j for j in base["jobs"] if j["mode"] == f"refControl_{s}")
        for label, opts in variants[i:] + variants[:i]:
            jobs.append(
                j
                | {
                    "program": str(executable),
                    "mode": f"ref{label}_{s}",
                    "settings": j["settings"] | opts,
                }
            )
    return {
        "version": version,
        "sha": pm.digest(executable),
        "source": pm.digest(
            pm.work / f"source-v{version}/crates/neoblender-render/src/metal_pt.metal"
        ),
        "input": pm.digest(pm.work / "scenes" / f"{SCENE}.nb"),
        "jobs": jobs,
    }


def main(root, n, action):
    d = root / f"round{n}"
    jobs = plan(root, n)
    if action == "run":
        assert (d / "PLAN.md").exists() and not (d / "batch.json").exists()
        dump(d / "batch.json", jobs)
        prev = root / "round151"
        assert (prev / "PLAN.md").exists() and not (prev / "batch.json").exists()
        dump(prev / "batch.json", controls.plan(root))
        mb.quiet.MAX_JOB_SECONDS = 410
        mb.batch(d, str(root), str(n), "worker")
        shutil.copy2(d / "lease.json", prev / "lease.json")
        return
    assert action == "worker"
    mb.locked()
    assert load(d / "batch.json") == jobs
    controls.main(root, "worker")
    measure(d, jobs)


def measure(d, jobs):
    mb.locked()
    invalid = set()
    for job in jobs["jobs"]:
        label = job["settings"]["NB_CORE_GLASS_STRATA"]
        if label in invalid:
            continue
        print(job["mode"], flush=True)
        r = execute(d, **(job | {"program": Path(job["program"])}))
        assert not any(r["limits"])
        if r["drift"]:
            invalid.add(label)
            dump(d / job["scene"] / job["mode"] / "invalid.json", {"drift": r["drift"]})
        log = (d / job["scene"] / job["mode"] / "gpu.log").read_text()
        validate(job, log)
        assert (
            log.count(
                f"nb: glass strata={STRATA[job['settings']['NB_CORE_GLASS_STRATA']]}"
            )
            == 4
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), int(sys.argv[2]), sys.argv[3])
