"""Measure whole image, peaks and originally registered 12-pixel tiles."""

from pathlib import Path
from scipy.ndimage import gaussian_filter
import sys, numpy as np
from audit import rgb, blocks
from evidence import score
from noise import windows, weights, rms
from references import base, root

tiles = {
    "stage": [(240, 132), (228, 156)],
    "perfume": [(696, 384), (1248, 564), (1188, 972)],
    "crescent": [(744, 612), (780, 672)],
    "kite": [(396, 1068)],
    "lantern": [(948, 852)],
}
old = Path("target/vol4")


def noise(d, n):
    p = [next((d / str(seed) / n).glob("*spp.png"), None) for seed in (1789, 8737)]
    if not all(p):
        return {}
    y = (rgb(p[0]) - rgb(p[1])) @ weights / np.sqrt(2)
    hp = y - gaussian_filter(y, 0.94)
    vals = {}
    for label, x, z, w, h in windows.get(n, []):
        roi = np.s_[z : z + h, x : x + w]
        vals[label] = round(float(rms(hp[roi])), 4)
        vals[label + "_all"] = round(float(rms(y[roi])), 4)
    return vals


def analyze(n, folders):
    p = root / "hero" / n / "reference-2048.png"
    ref = rgb(p)
    out = []
    for v in ["r4"] + folders:
        f = old / "film" if v == "r4" else base / v
        path = f / n / "035.png"
        if not path.exists():
            continue
        row = dict(scene=n, ver=v, **score(path, p))
        err = rgb(path) - ref
        tiles12 = blocks(err)
        iy, ix, k = np.unravel_index(abs(tiles12).argmax(), tiles12.shape)
        row.update(worst=round(float(tiles12[iy, ix, k]), 3), position=f'{ix*12},{iy*12},{"RGB"[k]}')
        for x, y in tiles.get(n, []):
            row[f"tile{x}_{y}"] = "/".join("%.2f" % c for c in tiles12[y // 12, x // 12])
        row.update(noise(old / "repeat/current" if v == "r4" else f, n))
        print(
            v,
            n,
            row["mae"],
            row["detail"],
            row["worst"],
            row["position"],
            *[
                x
                for k, x in row.items()
                if k.startswith("tile") or k in ("lit_smoke", "peak_smoke", "wall", "strip", "foot", "fold")
            ],
        )
        out.append(row)
    return out


if __name__ == "__main__":
    for n in sys.argv[1:]:
        analyze(n, ["trials/strata", "trials/joint", "trials/air", "fwd", "proposal", "film"])
