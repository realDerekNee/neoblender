"""Check how the fixed water-band diagnostic reacts to known blur.
No filtered sample is saved or used to render or score a candidate.
"""

import numpy as np
from glass_edge import get_images, root
from scipy.ndimage import gaussian_filter
from score import csvfile


def measure(linear):
    images, names = get_images(linear)
    space = "linear" if linear else "AgX"

    def grad(v):
        return v[271:351, 354:425] - v[269:349, 354:425]

    # Use contiguous chunks rather than individual pixels. These are
    # sensitivity checks across parts of the streak, not confidence limits.
    a, b, ref = [grad(v) for v in images[:3]]
    weights = a * b
    rows = []
    for key, v in zip(names[3:], images[3:]):
        rows.append((key, (grad(v) * ref).sum(axis=0)))
    # Cross the two directions so blur is applied to just one side and
    # the noise in each half remains independent of the other half.
    for sigma in (0, 0.25, 0.5, 0.75, 1, 1.5, 2):
        va, vb = [grad(gaussian_filter(v, sigma)) for v in images[:2]]
        rows.append((f"control-sigma-{sigma}", ((a * vb + b * va) * 0.5).sum(axis=0)))
    parts = np.array_split(np.arange(71), 5)
    for key, xy in rows:
        totals = [xy[p].sum() / weights[:, p].sum() for p in parts]
        yield dict(
            space=space,
            frame=key,
            ratio=xy.sum() / weights.sum(),
            **{f"from_{354 + p[0]}": n for p, n in zip(parts, totals)},
        )


if __name__ == "__main__":
    results = list(measure(True)) + list(measure(False))
    csvfile(root / "sensitivity.csv", results)
    for row in results:
        if "control-" in row["frame"] or ("1152" in row["frame"] and "3072" in row["frame"]):
            print(row["space"], row["frame"], *[round(float(n), 4) for n in list(row.values())[2:]])
