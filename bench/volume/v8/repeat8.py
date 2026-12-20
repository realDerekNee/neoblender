"""Separate repeated linear bias, seed variance, and delivered color errors."""

from session8 import base
from branches import zones, offsets
from evidence import table
from inspect_stages import patch
from crops8 import hero
from pathlib import Path
import numpy as np, sys


def measure(out):
    out.mkdir(exist_ok=True, parents=True)
    rows = []
    for n, x, y in zones:
        truth = patch(hero(n, 36), x, y, 12, 12)
        ref = np.load(hero(n, 36, "mean.npy"), mmap_mode="r")[::-1][y : y + 12, x : x + 12]
        for method in ("matched", "pilot"):
            files = [base / method / "windows" / f"{n}-{x}-{j}" for j in offsets[:16]]
            for label in ("raw", "oidn", "delivered"):

                def pixels(p):
                    if label == "delivered":
                        return patch(p.with_suffix(".png"), 58, 58, 12, 12)
                    if label == "raw":
                        return np.memmap(p.with_suffix(".aov"), "<f4", "r", offset=8, shape=(128, 128, 3))[
                            58:70, 58:70
                        ]
                    return np.memmap(p.with_suffix(".clean"), "<f4", "r", shape=(128, 128, 3))[58:70, 58:70]

                frames = np.stack([pixels(p) for p in files]).astype(float)
                delta = frames - (truth if label == "delivered" else ref)
                red = delta[..., 0].mean((1, 2))
                rows.append(
                    dict(
                        scene=n,
                        method=method,
                        stage=label,
                        seeds=len(files),
                        spp=512,
                        units="AgX8" if label == "delivered" else "linear",
                        delta_r=red.mean(),
                        delta_se=red.std(ddof=1) / len(files) ** 0.5,
                        min_r=red.min(),
                        max_r=red.max(),
                        rgb_rmse=np.mean(delta**2) ** 0.5,
                        per_pixel_sd=np.mean(frames.var(0, ddof=1)) ** 0.5,
                        rgb_rmse_of_mean=np.mean(delta.mean(0) ** 2) ** 0.5,
                        source_red_deltas=" ".join(map(str, red)),
                    )
                )
                print(
                    n,
                    method,
                    label,
                    *[
                        round(rows[-1][field], 5)
                        for field in ("delta_r", "delta_se", "rgb_rmse", "per_pixel_sd", "rgb_rmse_of_mean")
                    ],
                )
    table(out / "repeat16.csv", rows)


if __name__ == "__main__":
    measure(Path(sys.argv[1]))
