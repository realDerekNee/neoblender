"""Locate scalar detail-score deficits without changing either the mask or the verdict.

Use exactly the target-dependent top decile in score.metrics, even for
zero-overlap crops. Sum squared errors (not dB). The strongest signed
tile is post-selected and is not a significance test.
"""

from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import uniform_filter

from references import names, key, base, root
from evidence import table
from score import pixels
from verify_six import read
from plates import regions


def partition(ours, other, ref, crop):
    m = uniform_filter(ref, (7, 7, 1))
    v = (uniform_filter(ref * ref, (7, 7, 1)) - m * m) * (49 / 48)
    energy = v.mean(axis=2).ravel()
    top = np.argpartition(energy, -len(energy) // 10)[-len(energy) // 10 :]
    y, x = np.unravel_index(top, (1080, 1920))
    a, b, _ = crop
    mask = (a <= x) & (x < a + 384) & (b <= y) & (y < b + 216)
    sq = lambda p: ((p[y, x] - ref[y, x]) ** 2).mean(axis=1) * 255**2
    u, w = sq(ours), sq(other)
    grid = np.bincount((y // 24) * 80 + x // 24, u - w, minlength=80 * 45)
    iy, ix = divmod(int(np.argmax(grid)), 80)
    item = dict(
        selected=len(top),
        x=a,
        y=b,
        crop_selected=mask.sum(),
        native_mse=u.mean(),
        other_mse=w.mean(),
        excess_mse=(u - w).mean(),
        crop_contribution=(u - w)[mask].sum() / len(top),
        rest_contribution=(u - w)[~mask].sum() / len(top),
        peak_tile_x=ix * 24,
        peak_tile_y=iy * 24,
        peak_tile_contribution=grid.max() / len(top),
    )
    return item


def inspect(out, tag):
    rows = []
    sample = read(out, "halves")
    for t in read(out, "timing"):
        n, i = t["scene"], int(t["frame"])
        if n != "phone":
            continue
        folder = root / "hero" / key(n, i)
        candidate = pixels(base / "../vol6" / tag / n / f"{i-1:03d}.png")
        halves = [pixels(folder / p) for p in ("reference-1024.png", "holdout.png")]
        for k, label in enumerate("AB"):
            (r,) = [w for w in sample if w["scene"] == n and w["frame"] == str(i) and w["target"] == label]
            s = partition(candidate, halves[1 - k], halves[k], regions[n][0])
            for q, z in (("native_mse", "detail"), ("other_mse", "other_detail")):
                assert abs(-10 * np.log10(s[q] / 255**2) - float(r[z])) < 0.000501
            rows.append(dict(scene=n, frame=i, target=label, passed=r["passed"], **s))
        del candidate, halves
    table(out / "detail.csv", rows)
    fail = [r for r in rows if r["passed"] == "False"]
    print(len(rows), "directions;", len(fail), "failed")
    for r in fail:
        print(
            r["frame"],
            r["target"],
            *(
                round(float(r[k]), 4)
                for k in (
                    "excess_mse",
                    "crop_contribution",
                    "rest_contribution",
                    "peak_tile_x",
                    "peak_tile_y",
                )
            ),
        )


if __name__ == "__main__":
    inspect(Path(sys.argv[1]), sys.argv[2])
