"""Bounded check of routing and reduction at the long-reference threshold."""

import contextlib
import json
import os
import re
import sys

import numpy as np
from product_score import dest
from products import job, work
from score import csvout, pixels


def run():
    assert "NB_WAVEFRONT" not in os.environ
    for tag, option in (("auto", []), ("wave", ["NB_WAVEFRONT=1"]), ("fused", ["NB_WAVEFRONT=0"])):
        label = "phone_dark_split_" + tag
        with (dest / (label + ".log")).open("a") as log, contextlib.redirect_stderr(log):
            job(
                "round13",
                label,
                "NB_RENDER_CORE=1",
                "NB_DEBUG=1",
                "NB_ADAPTIVE=0",
                "SEED=42",
                "DENOISE=0",
                *option,
                work / "split" / "gpu_bench",
                "still",
                work / "scenes/phone_dark.nb",
                320,
                180,
                1024,
                1,
                "@/" + label,
            )
        print(label, flush=True)


def score():
    rows = []
    for tag in ("auto", "wave", "fused"):
        file = dest / ("phone_dark_split_" + tag)
        log = file.with_suffix(".log").read_text().split("clear / flock")[-1]
        assert not any(flag in log for flag in ("DISCARD", "Metal retry", "backoff=true"))
        data = json.loads(file.with_suffix(".jsonl").read_text())
        assert (data["w"], data["h"], data["device"], data["spp"], data["denoise"]) == (
            320,
            180,
            "metal",
            1024,
            False,
        )
        mode = "wavefront" if "hb: metal wf " in log else "fused"
        assert (mode == "fused") == (tag == "fused")
        t = re.findall(r"commands n=(\d+).*?max=([.0-9]+)", log)
        assert len(t) > 1
        im = pixels(data["png"])
        if tag == "auto":
            ref = im
        diff = np.abs(ref - im) * 255
        rows.append(
            {
                "mode": tag,
                "actual": mode,
                "size": "320x180",
                "spp": 1024,
                "checkpoints": len(t),
                "commands": sum(int(x[0]) for x in t),
                "max_ms": max(float(x[1]) for x in t),
                "changed_pixels": int(np.any(diff > 0, axis=2).sum()),
                "peak": round(float(diff.max())),
            }
        )
    assert rows[1]["peak"] <= 1 and rows[2]["peak"] <= 1
    csvout(dest / "split.csv", rows)


if __name__ == "__main__":
    {"run": run, "score": score}[sys.argv[2]]()
