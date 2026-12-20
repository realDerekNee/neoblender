"""Offline, post-hoc dark pixel check. Does not select, edit or reprice any frame."""

import sys
from pathlib import Path

import numpy as np
from physics_r2_report import read
from scipy.ndimage import median_filter
from trace_detail_gate import cameras, image
from trace_reference168 import covered, signed
from trace_score161 import save
from trace_suite164 import glass

REGIONS = {
    "whole": np.s_[:, :],
    "inner": np.s_[376:480, 550:710],
    "stripe": np.s_[584:, 754:769],
}


def detect(rgb):
    # Scene-linear arithmetic RGB means. Keep weak background texture out.
    mean = rgb.mean(axis=-1, dtype=np.float64)
    med = median_filter(mean, 3, mode="reflect")
    return (mean < 0.001) & (med > 0.008) & (mean < med / 10)


def summarize(root):
    d = root / "round162"
    complete = covered(root)
    ref = signed(root) if complete else None
    ref_mean = ref.mean(axis=2) if complete else None
    controls = cameras(root)
    rows = []

    def add(s, arm, v, raw=None):
        mask = detect(v)
        for region, box in REGIONS.items():
            hit = mask[box]
            rows.append(
                {
                    "seed": s,
                    "arm": arm,
                    "region": region,
                    "count": int(hit.sum()),
                    "reference_over_0.008": int((hit & (ref_mean[box] > 0.008)).sum())
                    if complete
                    else "",
                    "raw_below_0.001": int((hit & (raw[box] < 0.001)).sum())
                    if raw is not None
                    else "",
                }
            )

    if ref is not None:
        add(61463, "reference", ref)
    trials = read(d / "cases.csv")
    for i, s in enumerate(glass.SEEDS):
        add(s, "cycles", controls[s])
        for a in "AB":
            (x,) = [
                p
                for p in trials
                if p["scene"] == glass.SCENE and p["arm"] == a and int(p["pair"]) == i
            ]
            assert int(x["seed"]) == s
            f = Path(x["file"])
            add(s, a, image(f), image(f.with_suffix(".raw")).mean(axis=2))
    save(d / "spots.csv", rows)
    for row in rows:
        if row["region"] == "inner":
            print(*row.values())


if __name__ == "__main__":
    summarize(Path(sys.argv[1]).resolve())
