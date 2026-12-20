"""Trace budget experiment at a common 128 spp adaptive cap. Never run the fallback scene."""

import os
import sys
from pathlib import Path

import metal_batch as mb
import numpy as np
import product_metal as pm
import trace_cycles as tc
import trace_match as tm
from product_linear import load
from trace_breakdown import SAFE, dump

# Original automatic sampling versus the preset alone and plus an existing
# three-stage pilot. No projected emitter or glass shortcut in these tests.
ADAPT = {"NB_ADAPTIVE": "0.05"}
PRESET = {**ADAPT, **tm.TUNED}
FOCUS = {
    **PRESET,
    "NB_CORE_FOCUS": "12",
    "NB_CORE_OPAQUE_REFINE": "32",
    "NB_CORE_REFINE": "40",
    "NB_CORE_EARLY_SPAN": "1",
    "NB_CORE_SURROUND": "8",
    "NB_CORE_STABLE": "3",
    "NB_CORE_OIDN_BATCH": "1",
    "NB_CORE_AUX": "packed",
    "NB_CORE_ROI": "16",
}
MODES = {"old": {**ADAPT, **pm.flags["reference"]}, "base": PRESET, "fast": FOCUS}
NAMES = {"old": "原路径", "base": "优化追踪", "fast": "优化追踪 + 自适应分区"}


def config(root):
    plan = tc.config(root)
    plan["cycles"].update(
        use_adaptive_sampling=True,
        adaptive_threshold=float(np.float32(0.05)),
        adaptive_min_samples=0,
    )
    return plan


def worker(root, d):
    mb.locked()
    c = d / "cycles"
    plan = config(root)
    assert (
        plan == load(c / "plan.json")
        and (c / "cycles128.py").read_text() == pm.blender_script()
    )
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
    tc.verify(c, plan)
    tm.worker(d, MODES)


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    d = root / "round70"
    if sys.argv[2] == "worker":
        worker(root, d)
    elif sys.argv[2] == "run":
        assert not d.exists() and tm.PROGRAM.is_file()
        assert all(
            (root / "round68" / s / "fast_365/actual.json").is_file() for s in SAFE
        )
        c = d / "cycles"
        c.mkdir(parents=True)
        dump(c / "plan.json", config(root))
        (c / "cycles128.py").write_text(pm.blender_script())
        mb.batch(d, str(root), "worker")
    elif sys.argv[2] == "score":
        tm.assess(root, d, modes=MODES, names=NAMES, plan=config(root))
    else:
        raise SystemExit(2)
