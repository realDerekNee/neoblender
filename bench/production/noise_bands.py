"""Audit the production gate without changing its thresholds.

Compare each candidate against two disjoint sample sets. On the detailed
decile use another reference to select pixels, so its noise cannot select
itself into the score. Also retain the original, self-selected decile.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter
from score import ROOT, SCENES


def detail_mask(image):
    mean = uniform_filter(image, (7, 7, 1))
    power = np.mean((image - mean) ** 2, axis=2)
    return power >= np.quantile(power, 0.90)


def budget(x, a, b, ref, mask):
    """Errors in display RGB, MSE on [0,255]. Preserve signed cross terms."""
    if not (x.shape == a.shape == b.shape == ref.shape and x.shape[:2] == mask.shape and mask.any()):
        raise ValueError("empty mask or mismatched film")

    def mean(d):
        return float(np.mean(d[mask], dtype=np.float64))

    return dict(
        pixels=int(mask.sum()),
        mse=mean((x - ref) ** 2),
        noise=mean((a - b) ** 2) / 4,
        split=mean((x - a) * (x - b)),
        nonlinear=mean((x - ref) ** 2 - (x - (a + b) / 2) ** 2),
    )


def analyze(folder):
    def read(path):
        with Image.open(folder / path) as image:
            return np.array(image.convert("RGB"), np.float32)

    refs = {e: read(f"{e}_512r.png") for e in ("neo", "cycles")}
    masks = {e: detail_mask(r) for e, r in refs.items()}
    # Shared masks use exactly the same coordinates for both engines.
    # The two sources' samples must be independent for the cross-mask check.
    for e, ref in refs.items():
        a, b = [read(f"{e}_512r.{h}.png") for h in "ab"]
        if np.array_equal(a, b):
            raise ValueError("duplicate reference halves")
        excluded = set(json.loads((folder / f"{e}_512r.json").read_text())["seeds"])
        for path in sorted(folder.glob(e + "_*.json")):
            if not path.stem[len(e) + 1 :].isdigit():
                continue
            record = json.loads(path.read_text())
            if record["seed"] in excluded or record["ref"]:
                raise ValueError(path)
            image = read(path.with_suffix(".png").name)
            for label, mask in [
                ("all", np.ones(ref.shape[:2], bool)),
                ("neo_detail", masks["neo"]),
                ("cycles_detail", masks["cycles"]),
            ]:
                yield dict(
                    scene=folder.parent.name,
                    engine=e,
                    spp=record["spp"],
                    mask=label,
                    **budget(image, a, b, ref, mask),
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("round")
    parser.add_argument("output", type=Path)
    parser.add_argument("--scenes", nargs="+", choices=list(SCENES), default=list(SCENES))
    args = parser.parse_args()
    with args.output.open("w", newline="") as output:
        writer = None
        for scene in args.scenes:
            for row in analyze(ROOT / scene / args.round):
                if not writer:
                    writer = csv.DictWriter(output, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
