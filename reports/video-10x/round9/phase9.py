"""Look for a 3-frame brightness bias in the cyclic continuation experiment."""

from statistics import mean
import sys
import numpy as np
from grade9 import p, frames, store
from ship import old, luma, roi


def measure():
    movies = ("queue1", "burst4")
    groups = {(tag, label, i): [] for tag in movies for label in ("full", "metal") for i in range(3)}
    streams = [frames(old), *(frames(p / (k + ".mp4")) for k in movies)]
    for i, triple in enumerate(zip(*streams, strict=True)):
        base = luma(triple[0].astype("f"))
        for tag, pix in zip(movies, triple[1:], strict=True):
            diff = luma(pix.astype("f")) - base
            groups[tag, "full", i % 3].append(float(np.mean(diff, dtype=np.float64)))
            groups[tag, "metal", i % 3].append(float(np.mean(diff[roi], dtype=np.float64)))
    rows = []
    for tag in movies:
        for label in ("full", "metal"):
            samples = [groups[tag, label, i] for i in range(3)]
            assert all(len(g) == 80 for g in samples)
            m = list(map(mean, samples))
            rows.append(
                dict(
                    tag=tag,
                    region=label,
                    n=80,
                    phase0=m[0],
                    phase1=m[1],
                    phase2=m[2],
                    spread=max(m) - min(m),
                )
            )
    store("phase.csv", rows, "--verify" in sys.argv)
    for row in rows:
        print(row)


if __name__ == "__main__":
    measure()
