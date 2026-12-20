"""Inspect shape-key flow, and isolate receiver/blocker responses by paired differences."""
import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_erosion

from compare import metrics
from film import read_exr
from quality import csv_file, mean, rms


def films(folder):
    return [read_exr(folder / f) for f in ("neo.exr", "reference/cycles.exr")]


def motion(neo, cycles):
    actual, expected = (im["Hero.Vector"] for im in [neo, cycles])
    ids = [im["Hero.Object Index"][..., 0] for im in [neo, cycles]]
    yield dict(region="all", **metrics(actual, expected))
    for i, label in enumerate(["rigid", "shape_key", "static"], 1):
        support = (ids[0] == i) & (ids[1] == i)
        if not support.any():
            raise ValueError("no common samples for " + label)
        for name, mask in [("matched", support), ("interior", binary_erosion(support, iterations=2))]:
            for j, field in enumerate(["prev_x", "prev_y", "next_x", "next_y"]):
                a, b = actual[mask, j], expected[mask, j]
                yield dict(region=label+"_"+name, component=field, **metrics(a, b))


def light_delta(base, control, name):
    # Identical seeds on either side of each switch; changes in sampling
    # order can remain visible even where expected illumination is unchanged.
    for key in ("Combined", "Diffuse Direct", "Shadow Catcher"):
        key = "Hero." + key
        a, b = [x[key][..., :3] - y[key][..., :3] for x, y in zip(control, base, strict=True)]
        common_clay = (base[0]["Hero.Object Index"][..., 0] == 1) & (base[1]["Hero.Object Index"][..., 0] == 1)
        for region, mask in [("all", Ellipsis), ("clay", binary_erosion(common_clay, iterations=2))]:
            x, y = a[mask], b[mask]
            den = rms(x) * rms(y)
            yield dict(switch=name, channel=key, region=region,
                       response_rms=rms(x), reference_rms=rms(y),
                       cosine=mean(x*y)/den if den > 0 else None, **metrics(x, y))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("moving", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--receiver", type=Path)
    p.add_argument("--blocker", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    pair = films(args.moving)
    csv_file(args.out/"motion.csv", motion(*pair))
    if args.receiver and args.blocker:
        csv_file(args.out/"links.csv",
                 (row for name in ("receiver", "blocker")
                  for row in light_delta(pair, films(getattr(args, name)), name)))
