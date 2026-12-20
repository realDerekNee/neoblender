"""One FIFO for the nine phone seeds and the prepared-scene comparison."""

import shutil
import sys
from pathlib import Path

import metal_batch as mb
import product_metal as pm
import trace_production_r8 as pr
from product_linear import load
from trace_breakdown import dump, execute
from trace_stable import validate

PHONE = "phone_dark"


def plan(root, n):
    jobs = []
    exe = pm.work / f"v{n}/gpu_bench"
    pairs = [("Scan", "3"), ("Slot", "5")]
    for m in range(142, 145):
        d = root / f"round{m}"
        b = load(d / "batch.json")
        for j in b["jobs"]:
            if not j["mode"].startswith("ref80e085_"):
                continue
            seed = j["seed"]
            assert (
                pm.digest(pm.work / f"scenes/{PHONE}.nb")
                == load(d / PHONE / j["mode"] / "plan.json")["input"]
            )
            for label, edge in pairs:
                settings = j["settings"] | {
                    "NB_CORE_SCANLINES": "1",
                    "NB_CORE_PLANE_EDGE": edge,
                }
                jobs.append(
                    {
                        "round": m,
                        "reference": pm.digest(d / f"cycles/{PHONE}_{seed}.f32"),
                        "job": j
                        | {
                            "mode": f"ref{label}_{seed}",
                            "program": str(exe),
                            "settings": settings,
                        },
                    }
                )
            pairs.reverse()
    assert len(jobs) == 18
    return {"sha": pm.digest(exe), "jobs": jobs}


def main(root, n, action):
    d = root / f"round{n}"
    jobs = plan(root, n)
    if action == "run":
        assert (d / "PLAN.md").exists() and not (d / "batch.json").exists()
        dump(d / "batch.json", jobs)
        if n == 150:
            prev = root / "round149"
            assert (prev / "PLAN.md").exists() and not (prev / "batch.json").exists()
            dump(prev / "batch.json", pr.plan(root, 149))
        mb.quiet.MAX_JOB_SECONDS = 300
        mb.batch(d, str(root), str(n), "worker")
        if n == 150:
            shutil.copy2(d / "lease.json", prev / "lease.json")
        return
    assert action == "worker"
    mb.locked()
    assert load(d / "batch.json") == jobs
    for rec in jobs["jobs"]:
        j = rec["job"]
        print(j["mode"], flush=True)
        r = execute(d, **(j | {"program": Path(j["program"])}))
        assert not r["drift"] and not any(r["limits"])
        validate(j, (d / PHONE / j["mode"] / "gpu.log").read_text())
    if n == 150:
        pr.run(root, 149, "worker")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), int(sys.argv[2]), sys.argv[3])
