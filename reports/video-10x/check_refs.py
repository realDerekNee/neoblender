"""Sanity check the two smooth reference tracks, including silent incomplete GPU submissions."""
import hashlib
import subprocess as sp
import sys

import numpy as np
from bench import BASE, W, H, N, SCRATCH, clean, reference, truth


def check(scene):
    a = truth(scene)
    means = np.array([rgb.mean() for rgb in a])
    diff = np.array([np.abs(x.astype(np.float32) - y).mean() for x, y in zip(a[1:], a)])
    delta = np.abs(np.diff(means, 2))
    bad = set(np.flatnonzero(delta > .20) + 1)
    for i in np.flatnonzero(np.abs(diff / np.median(diff) - 1) > .20):
        bad.update([i, i+1])
    print(scene, "RGB delta min, median, max", diff.min(), np.median(diff), diff.max(),
          "max 2nd difference of frame means", delta.max(), "suspects", sorted(map(int, bad)))
    with reference(scene).open("rb") as f:
        print(hashlib.file_digest(f, "sha256").hexdigest(), reference(scene).name)
    return bad


def regenerate(scene, index):
    assert 0 <= index < N
    frame = SCRATCH / f"{scene}-{index}.rgba"
    sp.run([BASE, scene, str(W), str(H), str(N), "256", "reference", frame],
           env=dict(clean(), REF_FRAME=str(index)), check=True)
    size = W * H * 4
    assert frame.stat().st_size == size
    with reference(scene).open("r+b") as f:
        f.seek(index * size)
        f.write(frame.read_bytes())


if __name__ == "__main__":
    name, *replace = sys.argv[1:]
    # Regenerate only explicitly named indices. Never inspect a competing method here.
    for arg in replace:
        regenerate(name, int(arg))
    if check(name):
        raise SystemExit("Review suspect reference frames, then rerun with indices to regenerate")
