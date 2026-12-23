"""Localize a change in SSIM against the raw reference. Input light levels never enter the renderer."""

import json

import numpy as np
from product_score import Ref, dest, root, studio
from score import csvout, records

scene = "perfume_glass"
reference = Ref(json.loads((studio / "eq5" / "results.json").read_text())[scene]["nbref"]["png"])
levels = np.fromfile(dest / f"{scene}_planes.aov", "<f4", offset=8).reshape(3, 720, 1280, 3)[0].max(-1)
y, x = np.indices(levels.shape)
interior = (x >= 3) & (x < 1277) & (y >= 3) & (y < 717)
dim = (levels > 0.0001) & (levels <= 0.001)
middle = (x >= 480) & (x < 800)
masks = {
    "whole": interior,
    "middle": middle,
    "dim_middle": middle & dim,
    "dim_outside": ~middle & dim,
    "lower": y >= 480,
}


def ssim(stage, name):
    (render,) = records(root / f"round{stage}" / f"{scene}_{name}.jsonl")
    return reference.maps(render["png"])[2]


anchor = ssim(23, "roi8")
rows = []
for r in [25, 27]:
    test = ssim(r, "8_64_144")
    for key, mask in masks.items():
        area = mask & interior
        delta = (anchor - test)[area]
        rows.append(
            {
                "round": r,
                "region": key,
                "pixels": int(area.sum()),
                "anchor_ssim": round(float(anchor[area].mean()), 8),
                "test_ssim": round(float(test[area].mean()), 8),
                "contribution_to_frame_loss_ppm": round(float(delta.sum()) * 1e6 / interior.sum(), 3),
            }
        )
csvout(root / "round27" / "regions.csv", rows)
