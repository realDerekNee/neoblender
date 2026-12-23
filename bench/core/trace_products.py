"""Short paired product batches. No animation, speaker, or high-sample jobs."""

import os
import re
import sys
from pathlib import Path

import metal_batch as mb
import product_metal as pm
import trace_adaptive as ta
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
PILOT_HQ = {**ERROR, **CURVES}
BUDGET = {
    "mat": RESTORE["mat"],
    "curve": CURVES,
    "low": LOW,
    "quick": {**LOW, "NB_CORE_NET": "fast"},
    "high": {**PILOT_HQ, "NB_CORE_NET": "high"},
    "dual": PILOT_HQ,
    "full": {
        k: v
        for k, v in PILOT_HQ.items()
        if k not in ("NB_CORE_OIDN_BATCH", "NB_CORE_AUX", "NB_CORE_ROI")
    },
}
PAIR = {"old": OLD, "fast": FAST}


CHECK16 = {
    **RESTORE["mat"],
    "NB_ADAPTIVE_MIN": "8",
    "NB_CORE_OIDN_BATCH": "1",
    "NB_CORE_ROI": "16",
}
TILED = {
    "one16": {**CHECK16, "NB_CORE_AUX": "albedo"},
    "dual16": {**CHECK16, "NB_CORE_AUX": "packed"},
    "tiled": RESTORE["mat"],
}
FRESH = (1013, 2027, 4051)
REPEAT = {key: RESTORE[key] for key in ("old", "mat")}
REPEAT.update({key: BUDGET[key] for key in ("dual", "full")})


def seed_set(n):
    return FRESH if n == 79 else pm.seeds


def reference(root, n):
    spec = ta.config(root)
    if n == 79:
        source = spec["cases"]
        spec["cases"] = {
            f"{sc}_{k}": {**source[f"{sc}_{pm.seeds[0]}"], "seed": k}
            for sc in SAFE
            for k in seed_set(n)
        }
    return spec


def settings(n):
    return {
        74: (74, PAIR),
        75: (75, PAIR),
        76: (76, FILTERS),
        77: (77, RESTORE),
        78: (78, BUDGET),
        79: (78, REPEAT),
        83: (83, TILED),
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
    for i, s in enumerate(seed_set(n)):
        for j, scene in enumerate(SAFE):
            for mode in list(modes)[:: (-1 if (i + j) % 2 else 1)]:
                flags = modes[mode]
                if n == 83:
                    flags = {
                        **flags,
                        "NB_CORE_TRACE_PATHS": "262144"
                        if scene == SAFE[0]
                        else "131072",
                    }
                add(scene, f"{mode}_{s}", flags, seed=s)
    return {"sha": pm.digest(program), "jobs": jobs}


def main(root, op, n):
    d = root / f"round{n}"
    if op == "run":
        d.mkdir(parents=True, exist_ok=True)
        assert not (d / "batch.json").exists() and not (d / "lease.json").exists()
        if n == 79:
            c = d / "cycles"
            c.mkdir()
            dump(c / "plan.json", reference(root, n))
            (c / "cycles128.py").write_text(pm.blender_script())
        dump(d / "batch.json", plan(n))
        if n == 83:
            mb.quiet.MAX_JOB_SECONDS = 275
        mb.batch(d, str(root), "worker", str(n))
    elif op == "worker":
        mb.locked()
        p = load(d / "batch.json")
        assert plan(n) == p
        if n == 79:
            c = d / "cycles"
            assert load(c / "plan.json") == reference(root, n)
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
            ta.tc.verify(c, reference(root, n))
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
