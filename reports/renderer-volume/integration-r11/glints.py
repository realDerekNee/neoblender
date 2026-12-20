"""Post-hoc description of the short F16 highlight. Never used to select renderer settings."""
import csv
from pathlib import Path
import sys

import numpy as np
from PIL import Image


def run_lengths(bright):
    edges = np.diff(np.r_[0, bright.astype(int), 0])
    first = np.flatnonzero(edges == 1)
    end = np.flatnonzero(edges == -1)
    return end - first


def measure():
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent)
    rows = []
    for trial in ("rawPerfume", "activePerfume", "repeatPerfume"):
        for variant in ("ref0", "base", "edge", "shaft"):
            with Image.open(folder / "images" / trial / (variant + ".png")) as im:
                assert im.size == (1920, 1080)
                area = np.asarray(im.convert("RGB"))[811:839, 1032:1128]
            y = area @ np.array([.2126, .7152, .0722])
            for k in (150, 165, 180, 195, 210, 225):
                bright = y.max(0) >= k
                widths = run_lengths(bright)
                rows.append(dict(trial=trial, variant=variant, x=1032, y=811, w=96, h=28,
                                 threshold=k, peak=float(y.max()), lit_columns=int(bright.sum()),
                                 runs=len(widths), longest=int(max(widths, default=0))))
    with (folder / "glints.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    measure()
