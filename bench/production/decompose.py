"""Cross-renderer signal and noise estimates from disjoint display-space halves."""

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image
from score import ROOT, SCENES, quality


def block_mean(x, n):
    h, w, c = x.shape
    return x[: h // n * n, : w // n * n].reshape(h // n, n, w // n, n, c).mean((1, 3))


def decompose(a, b, x, y):
    # Never clamp a negative cross-product. A small ROI can have too few
    # independent samples for a meaningful signal estimate.
    if not (a.shape == b.shape == x.shape == y.shape) or not a.size:
        raise ValueError("mismatched references")
    if np.array_equal(a, b) or np.array_equal(x, y):
        raise ValueError("repeated reference halves")
    if not all(np.isfinite(t).all() for t in (a, b, x, y)):
        raise ValueError("non-finite reference")

    def mean(t):
        return float(np.mean(t, dtype=np.float64))

    a, b, x, y = (np.asarray(v, dtype=np.float32) for v in [a, b, x, y])
    nc = mean((a - b) ** 2) / 4
    nn = mean((x - y) ** 2) / 4
    gap = mean(((a + b - x - y) * 0.5) ** 2)
    signal = mean((a - x) * (b - y))
    paired = mean((a - y) * (b - x))
    return dict(
        total_mse=gap,
        cycles_noise=nc,
        neo_noise=nn,
        signal_mse=(signal + paired) / 2,
        signal_fraction=(signal + paired) / (2 * gap) if gap else None,
        orientation_delta=abs(signal - paired),
        noise_fraction=(nc + nn) / gap if gap else None,
    )


def analyze(path, scene, samples):
    halves = [
        np.asarray(Image.open(path / f"{e}_{samples}r.{k}.png").convert("RGB"), np.float32)
        for e in ["cycles", "neo"]
        for k in "ab"
    ]
    full = [Image.open(path / f"{e}_{samples}r.png").convert("RGB") for e in ["cycles", "neo"]]
    for n in (1, 4, 8, 16):
        ref = (
            full
            if n == 1
            else [Image.fromarray(block_mean(np.asarray(v, dtype="f"), n).round().astype("u1")) for v in full]
        )
        stats = decompose(*(halves if n == 1 else [block_mean(v, n) for v in halves]))
        yield dict(scene=scene, block=n, ssim=quality(*ref)[1], **stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("out", type=Path)
    p.add_argument("--scenes", nargs="+", default=list(SCENES))
    p.add_argument("--samples", type=int, default=512)
    a = p.parse_args()
    rows = [r for s in a.scenes for r in analyze(ROOT / s / a.tag, s, a.samples)]
    with a.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        if r["block"] in (1, 8):
            print(
                r["scene"],
                r["block"],
                *[round(r[k], 4) for k in ["ssim", "signal_fraction", "total_mse", "signal_mse"]],
            )
