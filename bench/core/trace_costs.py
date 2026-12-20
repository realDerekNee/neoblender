"""FIFO price search, only completed batches are eligible for reporting."""

import sys
from pathlib import Path

import metal_batch as mb
import product_metal as pm
from product_linear import load
from trace_breakdown import SAFE, dump, execute
from trace_products import TILED


def variants(n, scene):
    if n == 85:
        if scene == SAFE[0]:
            return [("one", s, {}) for s in (4, 6, 8, 12, 16, 24, 32)]
        hdr = {"NB_CORE_GUIDE_HDR": "1"}
        return [("hdr", s, hdr) for s in (8, 16, 24, 32, 48, 64, 128)]
    if n == 88:
        common = {"NB_PHYSICS_REFERENCE": "0", "NB_CORE_TILE_ADAPT": "1"}
        if scene == SAFE[1]:
            common["NB_CORE_GUIDE_HDR"] = "1"

        def early(k):
            return {
                **common,
                "NB_CORE_CHECK_EARLY": "1",
                "NB_ADAPTIVE_MIN": str(k),
                "NB_CORE_ROI": "32",
            }

        matched = {"NB_PHYSICS_REFERENCE": "1"}
        both = {"NB_CORE_AUX": "packed", "NB_CORE_NET": "joint"}
        trials = [
            ("base", 128, common),
            ("f4s", 96, early(4)),
            ("f4s", 128, early(4)),
            ("f8s", 96, early(8)),
            ("ref", 128, {**common, **matched}),
            ("ref4s", 96, {**early(4), **matched}),
        ]
        if scene == SAFE[0]:
            return trials + [
                ("f4s", 64, early(4)),
                ("joint4s", 96, {**early(4), **both}),
                ("joint8s", 96, {**early(8), **both}),
            ]
        return trials + [
            ("f8s", 128, early(8)),
            ("ideal", 128, {"NB_PHYSICS_REFERENCE": "0", "NB_CORE_TILE_ADAPT": "1"}),
        ]
    raise ValueError(n)


def plan(n):
    ver = {85: 85, 88: 88}[n]
    exe = pm.work / f"v{ver}/gpu_bench"
    jobs = []
    for i, seed in enumerate(pm.seeds):
        for scene in SAFE[:: (-1) ** i]:
            for label, spp, extra in variants(n, scene)[:: (-1) ** i]:
                flags = {
                    **TILED["one16"],
                    "NB_CORE_LOW_AUX": "1",
                    "NB_CORE_TRACE_PATHS": "262144" if scene == SAFE[0] else "131072",
                    "DENOISE": "1",
                    **extra,
                }
                assert 4 <= spp <= 128 and flags.get("NB_CORE_NET") != "fast"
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
    return {"sha": pm.digest(exe), "jobs": jobs}


def main(root, op, n):
    d = root / f"round{n}"
    if op == "run":
        d.mkdir(parents=True, exist_ok=True)
        assert not (d / "batch.json").exists() and not (d / "lease.json").exists()
        dump(d / "batch.json", plan(n))
        mb.quiet.MAX_JOB_SECONDS = 275
        mb.batch(d, str(root), "worker", str(n))
    elif op == "worker":
        mb.locked()
        batch = load(d / "batch.json")
        assert batch == plan(n)
        for j in batch["jobs"]:
            r = execute(d, **{**j, "program": Path(j["program"])})
            assert r["device"] == "metal" and r["drift"] == 0
    else:
        raise ValueError(op)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), sys.argv[2], int(sys.argv[3]))
