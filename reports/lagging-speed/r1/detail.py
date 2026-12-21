"""Measure spatial variation in the perfume dark window at a scale above pixel noise."""
import csv
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from verify import digest

here = Path(__file__).resolve().parent


def levels(png, sha):
    if digest(png) != sha:
        raise ValueError(f"unverified image {png}")
    with Image.open(png) as image:
        # Use the entire shared 59 x 69 window. Bins have widths/heights 9 or 10.
        block = np.asarray(image.convert("RGB"), dtype=float)[393:462, 619:678, :].mean(axis=2)
    return np.array([b.mean() for row in np.array_split(block, 7) for b in np.array_split(row, 6, axis=1)])


def rows(root):
    with (here / "sources.csv").open() as f:
        src, = [r for r in csv.DictReader(f) if r["scene"] == "perfume_glass"]
    ref = levels(root / "perfume_glass.png", src["reference_png_sha"])
    yield "reference", "8192", ref.mean(), ref.std(), 1., 0.
    for batch in ("high", "trim"):
        with (here / (batch + "-frames.csv")).open() as f:
            for row in csv.DictReader(f):
                png, = (root / batch / "p" / row["run"]).glob("*.png")
                a = levels(png, row["png_sha256"])
                yield batch, row["run"], a.mean(), a.std(), a.std() / ref.std(), (a - ref).std()


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["batch", "arm", "mean", "bin_std", "relative_to_ref", "residual_std"])
    writer.writerows(rows(Path(sys.argv[1])))
