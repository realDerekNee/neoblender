"""Measure positional agreement, including the Cycles split-half noise floor.
Uses only the three preselected development crops, never the anonymous set.
"""

from pathlib import Path
import sys
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from inspect_stages import patch, glass, W
from evidence import table
from references import key, root
from slot import base


def peaks(p, box):
    y = patch(p, *box) @ W
    z = y - gaussian_filter(y, 1.1)
    return np.argwhere((z >= 45) & (z == maximum_filter(z, size=3)))


def pair(a, b, tol):
    # Bipartite matching. One spot can explain only one reference maximum.
    if not len(a) or not len(b):
        return np.empty((0, 2), dtype=int)
    d = cdist(a, b)
    x, y = linear_sum_assignment(np.where(d <= tol, d, 1e6))
    return np.column_stack((x, y))[d[x, y] <= tol]


def score(out):
    rows = []
    for i in (6, 31, 36):
        n = "perfume"
        target = root / "hero" / key(n, i)
        f = f"{i-1:03d}.png"
        pts = {
            label: peaks(path, glass[n, i])
            for label, path in [
                ("V6", base.parent / "vol6/final" / n / f),
                ("V7", base / "tiers/take" / n / f),
                ("A", target / "reference-1024.png"),
                ("B", target / "holdout.png"),
                ("Cycles", target / "reference-2048.png"),
            ]
        }
        matched = pair(pts["A"], pts["B"], 1)
        pts["repeated"] = (pts["A"][matched[:, 0]] + pts["B"][matched[:, 1]]) * 0.5
        for l, r in (
            ("A", "B"),
            ("V6", "Cycles"),
            ("V7", "Cycles"),
            ("V6", "repeated"),
            ("V7", "repeated"),
        ):
            a, b = pts[l], pts[r]
            for tol in (0, 1, 2):
                if r == "repeated" and tol == 0:
                    continue
                m = len(pair(a, b, tol))
                rows.append(
                    dict(
                        frame=i,
                        source=l,
                        reference=r,
                        radius_px=tol,
                        peaks=len(a),
                        ref_peaks=len(b),
                        hits=m,
                        precision=m / len(a) if len(a) else "",
                        recall=m / len(b) if len(b) else "",
                    )
                )
                if tol == 1:
                    print(i, l, r, len(a), len(b), m)
    table(out / "peak-centers.csv", rows)


if __name__ == "__main__":
    score(Path(sys.argv[1]))
