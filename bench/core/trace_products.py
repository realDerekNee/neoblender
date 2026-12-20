"""Short paired product batches. No animation, speaker, or high-sample jobs."""

import re
import sys
from pathlib import Path

import metal_batch as mb
import product_metal as pm
from product_linear import load
from trace_adaptive import ADAPT, FOCUS, PRESET
from trace_breakdown import SAFE, dump, execute

OLD = {**ADAPT, **pm.flags["reference"]}
FAST = {**PRESET, "NB_CORE_SORT": "0"}
MAT = {**FAST, "NB_CORE_MATERIALS": "1"}
EARLY = {**FOCUS, **MAT}
PACK = {**MAT, "NB_CORE_OIDN_BATCH": "1", "NB_CORE_AUX": "packed", "NB_CORE_ROI": "16"}
FILTERS = {
    "ref": FAST,
    "mat": MAT,
    "net": {**PACK, "NB_CORE_NET": "fast"},
    "native": {**MAT, "NB_DENOISER": "metal-nn"},
    "pilot": {**EARLY, "NB_CORE_NET": "fast"},
}
ERROR = {**EARLY, "NB_CORE_ERROR": "1"}
RESTORE = {
    "old": {**OLD, "NB_GLASS_RESOLVE": "1"},
    "fast": {**FAST, "NB_GLASS_RESOLVE": "1"},
    "mat": {**MAT, "NB_GLASS_RESOLVE": "1"},
    "pilot": {**ERROR, "NB_GLASS_RESOLVE": "1", "NB_CORE_NET": "fast"},
}
CURVES = {**RESTORE["mat"], "NB_CORE_CURVES": "1"}
LOW = {
    **ERROR,
    **CURVES,
    "NB_CORE_FOCUS": "8",
    "NB_CORE_OPAQUE_REFINE": "24",
    "NB_CORE_REFINE": "24",
    "NB_CORE_SURROUND": "4",
}
BUDGET = {
    "mat": RESTORE["mat"],
    "curve": CURVES,
    "low": LOW,
    "quick": {**LOW, "NB_CORE_NET": "fast"},
    "mid": {**LOW, "NB_CORE_NET": "balanced"},
}
PAIR = {"old": OLD, "fast": FAST}


def settings(n):
    return {
        74: (74, PAIR),
        75: (75, PAIR),
        76: (76, FILTERS),
        77: (77, RESTORE),
        78: (78, BUDGET),
    }[n]


def plan(n):
    version, modes = settings(n)
    program = pm.work / f"v{version}/gpu_bench"
    jobs = []

    def add(sc, mode, flags, width=1280, spp=128, runs=4, seed=233):
        assert sc in SAFE and spp <= 128
        jobs.append(
            {
                "scene": sc,
                "mode": mode,
                "settings": {"DENOISE": "1", **flags},
                "w": width,
                "spp": spp,
                "runs": runs,
                "seed": seed,
                "program": str(program),
                "raw": True,
            }
        )

    if n == 74:
        for compact in ("0", "4"):
            add(SAFE[1], "tile" + compact, {"NB_GUIDE_COMPACT": compact}, 400, 4, 2)
    for i, s in enumerate(pm.seeds):
        for j, scene in enumerate(SAFE):
            for mode in list(modes)[:: (-1 if (i + j) % 2 else 1)]:
                add(scene, f"{mode}_{s}", modes[mode], seed=s)
    return {"sha": pm.digest(program), "jobs": jobs}


def main(root, op, n):
    d = root / f"round{n}"
    if op == "run":
        d.mkdir(parents=True, exist_ok=True)
        assert not (d / "batch.json").exists() and not (d / "lease.json").exists()
        dump(d / "batch.json", plan(n))
        mb.batch(d, str(root), "worker", str(n))
    elif op == "worker":
        mb.locked()
        p = load(d / "batch.json")
        assert plan(n) == p
        for job in p["jobs"]:
            job["program"] = Path(job["program"])
            r = execute(d, **job)
            f = d / job["scene"] / job["mode"]
            log = (f / "gpu.log").read_text()
            if job["scene"] == SAFE[1]:
                cmds = re.findall(r"nb: guide commands=(\d+) pixel_cap=(\d+)", log)
                assert len(cmds) == r["attempts"] and all(
                    int(cap) == 32768 and int(k) > 1 for k, cap in cmds
                )
    elif op == "score":
        from trace_product_report import assess

        assess(root, n)
    else:
        raise SystemExit(2)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), sys.argv[2], int(sys.argv[3]))
