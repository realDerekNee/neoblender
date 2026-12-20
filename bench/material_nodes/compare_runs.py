"""Verify equal-spp Metal/Cycles runs and plot their scene-linear results.

Usage: python3 bench/material_nodes/compare_runs.py OUT NAME PREVIOUS CURRENT
The two directories must contain full, independently scored render.py outputs
for the same scene, frame and pair of undenoised Cycles reference arrays.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from gates import assess
from render import score


def read(folder):
    run = json.loads((folder / "run.json").read_text())
    ref = json.loads((folder / "reference.json").read_text())
    source = json.loads((folder / "source.json").read_text())
    if run["result"]["device"] != "metal" or run["result"]["denoiser"] != "none":
        raise ValueError("expected undenoised Metal output")
    if run["job"]["spp"] != ref["spp"] or ref["seeds"] != [42, 83]:
        raise ValueError("expected the same sample count and both reference seeds")
    for name in ("cycles42.npy", "cycles83.npy", "neo-0.aov"):
        with (folder / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != run["sha256"][name]:
                raise ValueError(f"stale render file {folder / name}")
    (a, b, image), _ = score(folder)
    h, w = image.shape[:2]
    if w < 480:
        raise ValueError("visual comparisons require width >= 480")
    metrics = dict(
        width=w,
        height=h,
        spp=ref["spp"],
        seed=run["job"]["seed"],
        source_sha256=source["sha256"],
        image_sha256=run["sha256"]["neo-0.aov"],
        mean_cycles=float((a.mean() + b.mean()) / 2),
        mean_neo=float(image.mean()),
        **assess(a, b, image),
    )
    return a, b, image, metrics


def display(linear):
    # Apply exactly one global transform. Never fit exposure per image.
    x = np.maximum(linear, 0)
    x = x / (1 + x)
    srgb = np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)
    return Image.fromarray(np.uint8(np.clip(255 * srgb + 0.5, 0, 255)))


def compare(out, name, previous, current):
    a, b, x, old = read(previous)
    c, d, y, new = read(current)
    if not (np.array_equal(a, c) and np.array_equal(b, d)):
        raise ValueError("reference mismatch")
    if any(old[k] != new[k] for k in ("spp", "seed", "source_sha256")):
        raise ValueError("expected matching inputs")
    out.mkdir(parents=True, exist_ok=True)
    rows = [dict(scene=name, version=v, **q) for v, q in (("before", old), ("after", new))]
    with (out / f"{name}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    h, w = x.shape[:2]
    chart = Image.new("RGB", (3 * (w + 12) + 12, h + 78), "#151b22")
    pen = ImageDraw.Draw(chart)
    try:
        title = ImageFont.truetype("Arial.ttf", 17)
        sub = ImageFont.truetype("Arial.ttf", 14)
    except OSError:
        title = sub = ImageFont.load_default()
    panels = [
        (f"{name}   /   Cycles", f"Seeds 42 + 83    {old['spp']} spp each", (a + b) / 2),
        ("Neo   /   Before", f"{old['spp']} spp    Mean {old['energy_pct']:+.2f}%", x),
        ("Neo   /   After", f"{new['spp']} spp    Mean {new['energy_pct']:+.2f}%", y),
    ]
    for i, (label, detail, array) in enumerate(panels):
        left = 12 + i * (w + 12)
        pen.text((left, 12), label, fill="#f0f6fc", font=title)
        pen.text((left, 37), detail, fill="#9ddbd5", font=sub)
        chart.paste(display(array), (left, 66))
    chart.save(out / f"{name}.png")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("name")
    parser.add_argument("previous", type=Path)
    parser.add_argument("current", type=Path)
    args = parser.parse_args()
    if Path(args.name).name != args.name:
        parser.error("use a scene name without directory separators")
    compare(args.out, args.name, args.previous, args.current)
