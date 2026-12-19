"""Regression check for 1080-line demo crops, on independent split references."""

import argparse
import csv
from pathlib import Path

import numpy as np
from decompose import decompose
from PIL import Image
from score import ROOT

# x0, y0, x1, y1. Always evaluate all pixels in the rectangle, including edges.
REGIONS = {
    "classroom": {
        "left": (24, 600, 416, 936),
        "window": (1554, 0, 1920, 625),
        "below": (428, 657, 794, 882),
        "center": (803, 650, 990, 842),
        "beam": (528, 19, 724, 94),
        "ceiling": (0, 0, 1450, 200),
        "floor": (712, 824, 1092, 996),
    },
    "monster": {
        "nose": (478, 581, 626, 685),
        "body": (362, 777, 685, 933),
        "brow": (498, 581, 577, 656),
        "chin": (454, 722, 603, 818),
        "arm": (276, 615, 322, 658),
        "tail": (775, 562, 830, 614),
        "eye": (692, 725, 770, 805),
        "bed": (582, 398, 748, 494),
    },
    "flat": {
        "gubi": (163, 0, 263, 34),
        "shelf": (0, 0, 340, 300),
        "display": (0, 0, 155, 235),
        "wall": (369, 30, 523, 417),
        "pouf": (705, 819, 991, 948),
        "pouf_light": (431, 776, 553, 890),
        "sofa": (1315, 477, 1515, 585),
    },
}
# Other rows are diagnostics, not assertions about unchanged materials.
TARGETS = {
    "classroom": ("left", "below", "center", "window"),
    "monster": ("arm", "tail", "chin"),
    "flat": ("gubi", "shelf", "display"),
}


DETAIL_TARGETS = {
    "classroom": ("ceiling", "beam", "floor"),
    "monster": ("brow", "arm", "tail", "nose", "body"),
    "flat": ("pouf", "pouf_light"),
}


ROUND20_TARGETS = {"classroom": (), "monster": ("chin",), "flat": ("pouf_light",)}


def read_pair(folder, engine, width):
    pair = []
    for half in "ab":
        with Image.open(folder / f"{engine}_512r.{half}.png") as image:
            if image.size != (width, 1080):
                raise ValueError(f"wrong film in {folder}")
            pair.append(np.asarray(image.convert("RGB"), np.float32))
    return pair


def compare(before, after, targets=TARGETS):
    for scene, regions in REGIONS.items():
        width = {"classroom": 1920, "flat": 1767, "monster": 1080}[scene]
        old, new = (ROOT / scene / tag for tag in (before, after))
        a, b = read_pair(new, "cycles", width)
        if not all(
            np.array_equal(i, j) for i, j in zip((a, b), read_pair(old, "cycles", width), strict=True)
        ):
            raise ValueError(f"Cycles inputs differ in {scene}")
        first, second = (read_pair(folder, "neo", width) for folder in (old, new))
        for name, (x, y, u, v) in regions.items():

            def error(pair):
                return decompose(*(im[y:v, x:u] for im in (a, b, *pair)))["signal_mse"]

            baseline = error(first)
            actual = error(second)
            yield dict(
                scene=scene,
                region=name,
                x0=x,
                y0=y,
                x1=u,
                y1=v,
                old_signal_mse=baseline,
                new_signal_mse=actual,
                target=name in targets[scene],
                reduced=actual < baseline,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("before")
    parser.add_argument("after")
    parser.add_argument("out", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--regressions", action="store_true", help="check the chin and light pouf")
    group.add_argument("--details", action="store_true", help="check ceiling, floor, skin and upholstery")
    args = parser.parse_args()
    targets = ROUND20_TARGETS if args.regressions else DETAIL_TARGETS if args.details else TARGETS
    rows = list(compare(args.before, args.after, targets))
    with args.out.open("w", newline="") as output:
        w = csv.DictWriter(output, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    failed = [(r["scene"], r["region"]) for r in rows if r["target"] and not r["reduced"]]
    if failed:
        raise SystemExit(f"did not improve against baseline: {failed}")
