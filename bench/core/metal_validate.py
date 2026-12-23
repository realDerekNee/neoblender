"""Short, untimed API and shader validation, separate from every timing run."""

import os
import sys
from contextlib import redirect_stderr

from products import job, root, scenes, work

os.environ.update(
    MTL_DEBUG_LAYER="1",
    MTL_SHADER_VALIDATION="1",
    MTL_SHADER_VALIDATION_REPORT_TO_STDERR="1",
    MTL_SHADER_VALIDATION_ABORT_ON_FAULT="1",
    MTL_SHADER_VALIDATION_DUMP_PIPELINES="1",
)
variant = sys.argv[2] if len(sys.argv) > 2 else "verify"
assert variant in {"diag", "verify", "finalcheck"}
for scene in scenes:
    label = scene + "_validation" + ("" if variant == "diag" else "_" + variant)
    log = root / "round13" / (label + ".log")
    with log.open("a") as f, redirect_stderr(f):
        job(
            "round13",
            label,
            "NB_RENDER_CORE=1",
            "NB_CORE_DIAGNOSTICS=1",
            "NB_ADAPTIVE=0",
            "DENOISE=0",
            "SEED=42",
            work / variant / "gpu_bench",
            "still",
            work / "scenes" / (scene + ".nb"),
            161,
            91,
            4,
            1,
            "@/" + label,
        )
    txt = log.read_text().split("clear / flock")[-1]
    print(scene, [s[:120] for s in txt.splitlines() if "validat" in s.lower()][:4], flush=True)
