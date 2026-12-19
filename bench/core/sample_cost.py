"""Record actual pilot allocation and localize the residual against 8192 spp."""

import json
import re
import sys
from statistics import median

import numpy as np
from product_score import Ref, root, rows_of, studio
from score import csvout, records


def allocation(stage):
    d = root / stage
    rows = []
    for r in rows_of(d / "measurements.csv"):
        tag = r["scene"] + "_" + r["setting"]
        log = (d / (tag + ".log")).read_text().split("clear / flock")[-1]
        data = records(d / (tag + ".jsonl"))
        # A low cap can disable the ordinary adaptive schedule before
        # focus is considered. Associate each check with its render, not
        # a fixed count of checks divided by the number of settings.
        blocks = re.split(r"hb: metal (?:pso|wf) +", log)[1:]
        assert blocks and len(blocks) % len(data) == 0, (tag, len(blocks), len(data))
        times = len(blocks) // len(data)
        idx = next(i for i, v in enumerate(data) if v["spp"] == int(r["spp"]))
        selected = blocks[idx * times : (idx + 1) * times]
        part = [re.findall(r"nb: active (\d+)/921600 after (\d+)", b) for b in selected]
        if not any(part):
            assert all("adapt 0.000" in b for b in selected), tag
            prefix = int(r["spp"])
            live = 0
        else:
            assert all(len(m) == 1 for m in part), tag
            prefix = int(part[0][0][1])
            assert all(int(q[0][1]) == prefix for q in part)
            live = median(int(q[0][0]) for q in part[1:])
        rows.append(
            {
                "scene": r["scene"],
                "setting": r["setting"],
                "pilot": prefix,
                "cap": r["spp"],
                "live_pct": round(live / 9216, 3),
                "avg_spp": round(prefix + (int(r["spp"]) - prefix) * live / 921600, 3),
                "trace_ms": r["trace_ms"],
                "denoise_ms": r["denoise_ms"],
                "pass": r["passed"],
            }
        )
    assert rows
    csvout(d / "allocation.csv", rows)


def dark():
    s = "perfume_glass"
    r = json.loads((studio / "eq5" / "results.json").read_text())[s]
    ref = Ref(r["nbref"]["png"])
    fixed = next(q["png"] for q in r["nb_auto"] if q["spp"] == 128)
    start = ref.maps(fixed)[2][3:-3, 3:-3]
    a = np.fromfile(root / "round13" / (s + "_planes.aov"), "<f4", offset=8)
    luminance = a.reshape(3, 720, 1280, 3)[0].max(-1)[3:-3, 3:-3]
    rows = []
    for stage, setting in (("round14", "p8_quality"), ("round14", "s16_quality"), ("round15", "full")):
        path = root / stage / (s + "_" + setting + ".jsonl")
        if not path.is_file():
            continue
        v = records(path)[-1]
        diff = (ref.maps(v["png"])[2][3:-3, 3:-3] - start) * 1e6
        for lo, hi in zip((-1, 0, 0.0001, 0.001, 0.003), (0, 0.0001, 0.001, 0.003, np.inf)):
            mask = (luminance > lo) & (luminance <= hi)
            rows.append(
                {
                    "stage": stage,
                    "setting": setting,
                    "cap": v["spp"],
                    "linear_max_gt": lo,
                    "linear_max_le": hi,
                    "pixels": int(mask.sum()),
                    "ssim_delta_ppm": round(float(diff[mask].sum() / diff.size), 3),
                }
            )
    csvout(root / "round14" / "dark.csv", [x for x in rows if x["stage"] == "round14"])
    if any(x["stage"] == "round15" for x in rows):
        csvout(root / "round15" / "dark.csv", rows)


if __name__ == "__main__":
    if sys.argv[2] == "dark":
        dark()
    else:
        allocation(sys.argv[2])
