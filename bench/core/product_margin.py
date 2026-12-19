"""Attribute phone SSIM loss to the margins, transition strips and full-width centre."""

import json
import sys

import numpy as np
from product_score import Ref, root, rows_of, studio
from score import csvout, records

anchor, trial = (root / stage for stage in sys.argv[2:])
scene = "phone_dark"
ref = Ref(json.loads((studio / "eq5/results.json").read_text())[scene]["nbref"]["png"])
xx = np.arange(1280)[None, :]
yy = np.arange(720)[:, None]
valid = (xx >= 3) & (xx < 1277) & (yy >= 3) & (yy < 717)
out = []


def grades(folder):
    return {r["setting"]: r for r in rows_of(folder / "allocation.csv") if r["scene"] == scene}


def maps(folder, name):
    (record,) = records(folder / f"{scene}_{name}.jsonl")
    return ref.maps(record["png"])


base, sample = grades(anchor), grades(trial)
assert sample.keys() == base.keys() and len(base) == 3
for setting, item in sample.items():
    left, right = int(item["full_lo"]), int(item["full_hi"])
    assert 32 <= left < right - 64 and right <= 1248
    assert all(item[k] == base[setting][k] for k in ("full_lo", "full_hi", "margin_stride"))
    _, e, ss = maps(trial, setting)
    _, eb, sb = maps(anchor, setting)
    span = (xx >= left - 32) & (xx < right + 32)
    inner = (xx >= left + 32) & (xx < right - 32)
    regions = {"outer": ~span, "seams": span & ~inner, "centre": inner}
    loss = 0.0
    for name, mask in regions.items():
        area = valid & mask
        delta = float((sb[area] - ss[area]).sum(dtype=np.float64)) * 1e6 / valid.sum()
        loss += delta
        out.append(
            {
                "setting": setting,
                "anchor": anchor.name,
                "trial": trial.name,
                "region": name,
                "pixels": int(area.sum()),
                "anchor_rms_255": round(float(np.sqrt(eb[area].mean())) * 255, 5),
                "trial_rms_255": round(float(np.sqrt(e[area].mean())) * 255, 5),
                "frame_loss_ppm": round(delta, 3),
            }
        )
    assert abs(loss - (sb[valid] - ss[valid]).mean(dtype=np.float64) * 1e6) < 0.0001
csvout(trial / "regions.csv", out)
