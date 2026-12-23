"""Compare independent samples at the same camera. No motion or reference noise in this test."""

from pathlib import Path
import sys
import numpy as np
from scipy.ndimage import gaussian_filter
from audit import rgb
from evidence import table
from capture import base

windows = {
    "stage": [("lit_smoke", 102, 50, 320, 178), ("peak_smoke", 221, 122, 72, 70)],
    "perfume": [
        ("wall", 1064, 486, 320, 178),
        ("strip", 1243, 479, 44, 186),
        ("foot", 1180, 929, 110, 100),
    ],
    "crescent": [("fold", 696, 560, 126, 146)],
}
weights = np.array([0.2126, 0.7152, 0.0722], np.float32)


def delta(version, name):
    x, y = [
        rgb(next((base / "repeat" / version / str(seed) / name).glob("*.png"))) for seed in [1789, 8737]
    ]
    assert np.any(x != y)
    noise = ((x - y) @ weights) / np.sqrt(2)
    return noise, noise - gaussian_filter(noise, 0.94)


def rms(x):
    return np.sqrt(np.mean(x * x))


def check(out):
    rows = []
    rng = np.random.default_rng(14623)
    for n, windows_n in windows.items():
        old = delta("old", n)
        new = delta("current", n)
        for label, x, y, w, h in windows_n + [("frame", 0, 0, 1920, 1080)]:
            k = 12
            rect = np.s_[y : y + h, x : x + w]

            def tiles(q):
                a = q[rect]
                return (
                    (a[: h // k * k, : w // k * k] ** 2)
                    .reshape(h // k, k, w // k, k)
                    .mean(axis=(1, 3))
                    .ravel()
                )

            a, b = tiles(old[1]), tiles(new[1])
            r = rng.integers(len(a), size=(500, len(a)))
            lo, hi = np.percentile(100 * (1 - np.sqrt(b[r].mean(axis=1) / a[r].mean(axis=1))), [2.5, 97.5])
            u, v = old[1][rect], new[1][rect]
            rows.append(
                dict(
                    scene=n,
                    roi=label,
                    x=x,
                    y=y,
                    width=w,
                    height=h,
                    old_rms=rms(old[0][rect]),
                    new_rms=rms(new[0][rect]),
                    old_hp=rms(u),
                    new_hp=rms(v),
                    reduction_pct=100 * (1 - rms(v) / rms(u)),
                    resample_low=lo,
                    resample_high=hi,
                    p99_old=np.percentile(abs(u), 99),
                    p99_new=np.percentile(abs(v), 99),
                )
            )
            print(
                n,
                label,
                *(round(float(z), 3) for z in (rms(u), rms(v), 100 * (1 - rms(v) / rms(u)), lo, hi)),
                flush=True
            )
    table(out / "noise.csv", rows)


if __name__ == "__main__":
    check(Path(sys.argv[1]))
