"""Report display error separately from unexposed sample means."""

from pathlib import Path
from references import root, key
from evidence import table, load
from inspect_stages import patch, glass, W
from spark import stats
from slot import base
import numpy as np, sys
from scipy.ndimage import gaussian_filter


def build(tag, out):
    take = base / tag / "take"
    old = base.parent / "vol6/final"
    tasks = [
        ("perfume", 6, *glass["perfume", 6]),
        ("perfume", 31, *glass["perfume", 31]),
        ("perfume", 36, *glass["perfume", 36]),
        ("perfume", 36, 696, 384, 12, 12),
        ("crescent", 36, 792, 732, 12, 12),
        ("crescent", 36, 696, 560, 126, 146),
    ]
    rows = []
    for n, i, x, y, w, h in tasks:
        dst = take / n / f"{i-1:03d}.png"
        ref = root / "hero" / key(n, i)
        if not dst.is_file():
            continue
        files = [
            ("R6", old / n / dst.name),
            ("R7", dst),
            ("A", ref / "reference-1024.png"),
            ("B", ref / "holdout.png"),
            ("Cycles", ref / "reference-2048.png"),
        ]
        rgb = patch(files[-1][1], x, y, w, h)
        for label, f in files:
            m = patch(f, x, y, w, h)
            r = stats(m, rgb)
            r.update(zip(("dr", "dg", "db"), (m - rgb).mean((0, 1))))
            r["dy"] = float(((m - rgb) @ W).mean())
            r["max_abs"] = float(np.max(np.abs(m - rgb)))
            rows.append(dict(scene=n, frame=i, x=x, y=y, w=w, h=h, version=label, **r))
            if label in ("R6", "R7", "Cycles"):
                print(
                    n,
                    i,
                    x,
                    label,
                    *(
                        round(float(r[k]), 2)
                        for k in (
                            "hf",
                            "peak98",
                            "bright",
                            "peak_hp",
                            "rms",
                            "corr",
                            "column_rms",
                            "dr",
                            "dy",
                        )
                    ),
                )
    if rows:
        table(out / "spark.csv", rows)


if __name__ == "__main__":
    build(sys.argv[1], Path(sys.argv[2]))
