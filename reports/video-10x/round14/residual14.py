"""Descriptive low-contrast luma error, never used for sampling, filtering or grading."""

import sys
import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter

from center14 import sources
from score14 import g, keys, p, q, references


def block_sum(x, size):
    h, w = x.shape
    return x.reshape(h // size, size, w // size, size).sum(axis=(1, 3))


def partition(error, mask, size):
    # Orthogonal projection of masked residuals onto block constants. Empty blocks
    # contribute zero. Do not mix bright contours into mostly flat blocks.
    n = mask.sum()
    residual = np.where(mask, error, 0.0)
    block_n = block_sum(mask, size)
    sums = block_sum(residual, size)
    means = sums / np.maximum(block_n, 1)
    offset = np.sum(sums * means) / n
    dc = np.sum(residual) / n
    mse = np.sum(residual**2) / n
    spread = np.sum((means - dc) ** 2 * block_n) / n
    local = np.sum(np.where(mask, (error - means.repeat(size, 0).repeat(size, 1)) ** 2, 0.0)) / n
    assert abs(dc**2 + spread - offset) < 1e-9 and abs(offset + local - mse) < 1e-9
    return dict(signed=dc, bias_mse=dc**2, across_mse=spread, within_mse=local, mse=mse)


def compare(k, verify):
    truth = references(k, True)
    rows = []
    centers = q.table(p / (k + "-center.csv"))
    for i in (16, 103, 229):
        y = g.assess6.luma(truth[i].astype("f"))
        low = ((maximum_filter(y, 3) - minimum_filter(y, 3)) <= 2)[g.box]
        for arm, tag in (("base", k + "-64"), ("new", k)):
            for stage, image in zip(("input", "decoded"), sources(k, tag, i), strict=True):
                error = (g.assess6.luma(image.astype("f")) - y)[g.box].astype("d")
                (match,) = [v for v in centers if (int(v["frame"]), v["arm"], v["stage"]) == (i, arm, stage)]
                assert int(low.sum()) == int(match["low_n"])
                assert abs(abs(error[low]).sum() / low.size - float(match["low"])) < 1e-6
                for size in (4, 12):
                    rows.append(dict(frame=i, arm=arm, stage=stage, block=size, pixels=low.sum(),
                                     **partition(error, low, size)))
    g.store(k + "-residual.csv", rows, verify)
    for size in (4, 12):
        for stage in ("input", "decoded"):
            # Same three frames, equal frame weights as in the central gate.
            diffs = {}
            for key in ("bias_mse", "across_mse", "within_mse", "mse"):
                diffs[key] = sum(x[key] * (1 if x["arm"] == "new" else -1) for x in rows
                                 if x["block"] == size and x["stage"] == stage) / 3
            print(k, size, stage, {key: round(float(v), 6) for key, v in diffs.items()})


if __name__ == "__main__":
    for k in [k for k in keys if k in sys.argv] or keys:
        compare(k, "--verify" in sys.argv)
