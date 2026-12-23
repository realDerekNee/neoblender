"""Bounded validation of command/encoder instrumentation. No timings or stress workloads."""

import contextlib
import json
import os
import re

from products import work
from run import job, root
from score import csvout, pixels

stage = "round22/checks"
folder = root / stage
folder.mkdir(parents=True, exist_ok=True)
os.environ.update(MTL_DEBUG_LAYER="1", NB_BENCH_STOP_ON_RESET="1")
out = []
for mode in ("0", "encoders", "stages"):
    label = "dispatch_" + mode
    receipt = folder / f"{label}.jsonl"
    log = folder / f"{label}.log"
    if not receipt.exists():
        with log.open("a") as stderr, contextlib.redirect_stderr(stderr):
            job(
                stage,
                label,
                "NB_RENDER_CORE=1",
                "NB_WAVEFRONT=1",
                "NB_CORE_LOBES=1",
                f"NB_CORE_DIAGNOSTICS={mode}",
                "NB_DEBUG=1",
                "NB_ADAPTIVE=0",
                "DENOISE=0",
                "SEED=42",
                work / "encoders" / "gpu_bench",
                "still",
                work / "scenes" / "perfume_glass.nb",
                320,
                180,
                2,
                1,
                "@/" + label,
            )
    meta = json.loads(receipt.read_text())
    assert (meta["device"], meta["spp"], meta["w"], meta["h"]) == ("metal", 2, 320, 180)
    raw = log.read_text().split("clear / flock")[-1]
    assert "hb: metal wf" in raw and "DISCARD" not in raw and "Metal retry" not in raw
    assert ("per-stage encoder diagnostics" in raw) == (mode == "encoders")
    n = int(re.search(r"nb: commands n=(\d+)", raw)[1])
    steps = int(re.search(r"steps (\d+), batch", raw)[1])
    frame = pixels(meta["png"])
    if mode == "0":
        baseline = frame
    diff = abs(frame - baseline) * 255
    out.append(
        {
            "mode": mode,
            "width": 320,
            "height": 180,
            "spp": 2,
            "metal_steps": steps,
            "trace_commands": n,
            "max_delta": round(float(diff.max())),
            "changed_pixels": int((diff.max(-1) > 0).sum()),
        }
    )
    assert n == (steps * 5 if mode == "stages" else 1)
    assert diff.max() == 0
csvout(folder.parent / "dispatch.csv", out)
print(out)
