"""R6 single-frame allocation search and a held-out, frozen confirmation round."""

import os
import sys
from pathlib import Path

import metal_batch as mb
import product_metal as pm
import trace_adaptive as ta
from physics_r2_report import read
from product_linear import load
from trace_breakdown import SAFE, dump, execute
from trace_holdout import plan as holdout_plan
from trace_products import TILED, reference


def options(scene):
    phone = scene == SAFE[0]

    def candidate(first, threshold, *, joint=False, match=False):
        plan = {
            **TILED["one16"],
            "NB_CORE_LOW_AUX": "1",
            "NB_CORE_ROI": "32",
            "NB_CORE_CHECK_EARLY": "1",
            "NB_ADAPTIVE": str(threshold),
            "NB_ADAPTIVE_MIN": str(first),
            "NB_CORE_TILE_ADAPT": "1",
            "NB_PHYSICS_REFERENCE": str(int(match)),
        }
        if not phone:
            plan["NB_CORE_GUIDE_HDR"] = "1"
        if joint:
            assert phone
            plan.update(NB_CORE_AUX="packed", NB_CORE_NET="joint")
        return plan

    if phone:
        return [
            ("t7s", 64, candidate(4, 0.07)),
            ("t9s", 80, candidate(4, 0.09)),
            ("t10s", 96, candidate(4, 0.1)),
            ("j9s", 80, candidate(4, 0.09, joint=True)),
            ("j10s", 96, candidate(4, 0.1, joint=True)),
            ("ref9s", 80, candidate(4, 0.09, match=True)),
            ("refj9s", 80, candidate(4, 0.09, joint=True, match=True)),
            ("refj10s", 96, candidate(4, 0.1, joint=True, match=True)),
        ]
    return [
        ("t4s", 112, candidate(4, 0.035)),
        ("t5s", 80, candidate(8, 0.05)),
        ("t7s", 96, candidate(8, 0.075)),
        ("t10s", 112, candidate(8, 0.1)),
        ("ref5s", 80, candidate(8, 0.05, match=True)),
        ("ref7s", 96, candidate(8, 0.075, match=True)),
        ("ref5s", 96, candidate(8, 0.05, match=True)),
    ]


def original():
    return (
        "old",
        128,
        {**pm.flags["reference"], "NB_ADAPTIVE": "0.05", "NB_PHYSICS_REFERENCE": "0"},
    )


def variants(n, scene):
    if n == 89:
        return [*options(scene), original()]
    raise ValueError(n)


def plan(n):
    """Reconstruct the discarded batch for offline diagnostics only."""
    assert n == 89
    exe = pm.work / "v88/gpu_bench"
    jobs = []
    for pos, seed in enumerate(pm.seeds):
        for scene in SAFE[:: (-1) ** pos]:
            for label, spp, opts in variants(n, scene)[:: (-1) ** pos]:
                flags = {
                    **opts,
                    "NB_CORE_TRACE_PATHS": "262144" if scene == SAFE[0] else "131072",
                    "DENOISE": "1",
                }
                assert flags.get("NB_CORE_NET") in (None, "joint")
                jobs.append(
                    {
                        "scene": scene,
                        "mode": f"{label}{spp}_{seed}",
                        "settings": flags,
                        "w": 1280,
                        "spp": spp,
                        "runs": 4,
                        "seed": seed,
                        "program": str(exe),
                        "raw": True,
                    }
                )
    assert len({(j["scene"], j["mode"]) for j in jobs}) == len(jobs)
    return {"sha": pm.digest(exe), "jobs": jobs}


def main(root, op, n):
    if n != 90:
        raise ValueError(
            "R89 disabled after device recovery. Use trace_discard.py offline."
        )
    d = root / f"round{n}"
    c = d / "cycles"
    batch = holdout_plan(root)
    assert read(d / "selection.csv") == [
        {k: str(v) for k, v in r.items()} for r in batch["selection"]
    ]
    if op == "run":
        d.mkdir(parents=True, exist_ok=True)
        assert not (d / "batch.json").exists() and not (d / "lease.json").exists()
        c.mkdir()
        dump(c / "plan.json", reference(root, 79))
        (c / "cycles128.py").write_text(pm.blender_script())
        dump(d / "batch.json", batch)
        mb.quiet.MAX_JOB_SECONDS = 385
        mb.batch(d, str(root), "worker", str(n))
    elif op == "worker":
        mb.locked()
        jobs = load(d / "batch.json")
        assert jobs == batch
        spec = reference(root, 79)
        assert load(c / "plan.json") == spec
        assert (c / "cycles128.py").read_text() == pm.blender_script()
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
        for j in jobs["jobs"]:
            r = execute(d, **{**j, "program": Path(j["program"])})
            assert r["device"] == "metal" and r["drift"] == 0
    else:
        raise ValueError(op)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), sys.argv[2], int(sys.argv[3]))
