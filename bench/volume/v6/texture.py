"""Describe the two textures after the protocol was set, without changing its verdicts."""

from pathlib import Path
import sys, csv
import numpy as np
from scipy.ndimage import gaussian_filter
from PIL import Image
from references import root, base, key, names, frames
from plates import regions
from noise import weights, rms
from evidence import table


def analyze(out, tag):
    rows = []
    for n in names:
        x, y, _ = regions[n][0]
        for i in frames:
            d = root / "hero" / key(n, i)
            ref = d / "reference-2048.png"
            if not (d / "holdout.png").exists():
                continue
            paths = [base / "../vol6" / tag / n / f"{i-1:03d}.png", ref]

            def patch(p):
                with Image.open(p) as im:
                    return (
                        np.array(im.convert("RGB").crop((x - 10, y - 10, x + 394, y + 226)), dtype=np.float32)
                        @ weights
                    )

            a, b = map(patch, paths)
            # Shared, symmetric low-gradient mask on unscaled RGB-code luminance.
            core = np.s_[10:-10, 10:-10]
            dy, dx = np.gradient(gaussian_filter((a + b) * 0.5, 2.0))
            grad = np.hypot(dx, dy)[core]
            mask = grad <= np.median(grad)

            def energy(t):
                return float(rms((t - gaussian_filter(t, 0.94))[core][mask]))

            u, v = energy(a), energy(b)
            rows.append(
                dict(
                    scene=n,
                    frame=i,
                    x=x,
                    y=y,
                    area=int(mask.sum()),
                    native_high_rms=u,
                    cycles_high_rms=v,
                    ratio=u / max(v, 1e-8),
                )
            )
    table(out / "texture.csv", rows)
    for n in names:
        ratios = [r["ratio"] for r in rows if r["scene"] == n]
        if ratios:
            print(
                n, len(ratios), *[round(float(t), 4) for t in [min(ratios), np.median(ratios), max(ratios)]]
            )


if __name__ == "__main__":
    analyze(Path(sys.argv[1]), sys.argv[2])
