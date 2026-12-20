"""Out-of-score sensitivity check. Keep the three fixed windows and add context before finding peaks."""

from locations9 import sites, reference, match, pair, peaks, base, key, root, base8, table
from scipy.spatial.distance import cdist
import numpy as np
import sys
from pathlib import Path


def test(folder):
    totals = {}
    data = []
    offsets = []
    for i in sites:
        (x, y, w, h), original, repeat = reference(i)
        d = root / "hero" / key("perfume", i)
        header = {"A": d / "reference-1024.png", "B": d / "holdout.png", "combined": d / "reference-2048.png"}
        inputs = {"R8": base8 / "pilot/take/perfume" / f"{i-1:03d}.png"}
        for tag in ["rna-glass1280", "rna-glass1536", "rna-glass80"]:
            p = base / tag / "study/perfume" / f"{i-1:03d}.png"
            if p.exists():
                inputs[tag] = p
        for tag in ["soft2048-80-100", "soft2048-96-100"]:
            inputs[tag] = base / tag / str(i) / "mix.png"

        def padded(p):
            a = peaks(p, (x - 6, y - 6, w + 12, h + 12)) - 6
            return a[((a >= 0) & (a < [h, w])).all(1)]

        targets = {k: padded(p) for k, p in header.items()}
        line = np.fromfile(base / "formal" / "sweep-80" / f"{i}-1792.samples", "<u2").reshape(192, 112)
        mx, my = x - 944, y - (384 if i == 6 else 460)
        cover = line[my : my + h, mx : mx + w]
        rep = dict(pair(original, repeat, 1))
        for j, (r, c) in enumerate(original):
            if cover[r, c] == 1792:
                continue
            for name, p in {**header, **inputs}.items():
                near = cdist(original[[j]], padded(p)).min()
                offsets.append(
                    dict(
                        frame=i,
                        x=x + c,
                        y=y + r,
                        samples=cover[r, c],
                        repeated=j in rep,
                        variant=name,
                        nearest_with_context=round(near, 4),
                    )
                )
        for name, p in {"A:B": header["A"], **inputs}.items():
            a = padded(p)
            b = targets["B" if name == "A:B" else "combined"]
            hit = len(pair(a, b, 1))
            row = dict(
                frame=i, variant=name, peaks=len(a), target=len(b), hits=hit, f1=2 * hit / (len(a) + len(b))
            )
            data.append(row)
            tot = totals.setdefault(name, np.zeros(3, int))
            tot += [len(a), len(b), hit]
    for tag, (a, b, n) in totals.items():
        print(tag, a, b, n, round(2 * n / (a + b), 5))
    print(offsets)
    table(folder / "padding.csv", data)
    table(folder / "missed.csv", offsets)


if __name__ == "__main__":
    test(Path(sys.argv[1]))
