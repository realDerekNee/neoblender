"""Localize persistent foreground differences by native first-hit material.

These masks use the intersection of the two Neo trials, so the rows are for
diagnosis only. Ranking uses fixed rectangles and the full image in quality.py.
"""
import argparse
import gzip
import json
import struct
from pathlib import Path

import numpy as np

from film import read_exr
from quality import FG, csv_file, error_budget, mean, pair


def material_ids(folder):
    spec = json.loads((folder/"scene.json").read_text())
    names = {value: name for name, value in spec["identities"][1].items()}
    blocks = [0]
    for block, row in zip(spec["blocks"], spec["layer_blocks"], strict=True):
        blocks.extend([row["ids"][1]]*((block[1]+65535)//65536))
    raw = folder/"layer.nbf"
    with (raw.open("rb") if raw.exists() else gzip.open(folder/"layer.nbf.gz", "rb")) as f:
        magic, w, h, spp, planes = struct.unpack("<4s4I", f.read(20))
        if (magic, w, h) != (b"NBF3", spec["width"], spec["height"]) or planes < 26 or not spp:
            raise ValueError("wrong diagnostic film")
        f.seek(20 + 21*w*h*12)
        ids = np.frombuffer(f.read(w*h*12), "<f4").reshape(h, w, 3)[..., 0]
    if not np.isfinite(ids).all() or np.any(ids != np.floor(ids)) or ids.min() < 0 or ids.max() >= len(blocks):
        raise ValueError("invalid layer object index")
    return names, np.asarray(blocks)[ids.astype(int)]


def scores(high, low, trials):
    groups = {}
    for label, paths in (("reference", high), ("Cycles", low), ("Neo", trials)):
        filename = "neo.exr" if label == "Neo" else "cycles.exr"
        groups[label] = [read_exr(d/filename)[FG][..., :3].copy() for d in paths]
    masks = []
    for d in trials:
        graph = json.loads((d/"graph.json").read_text())
        i = next(i for i, layer in enumerate(graph["layers"]) if layer["name"] == "Foreground")
        masks.append(material_ids(d/str(i)))
    (names, a), (other, b) = masks
    if names != other:
        raise ValueError("material identities differ")
    truth = pair(*groups["reference"]).astype(np.float64)
    mse = {engine: mean([mean((x-truth)**2) for x in groups[engine]]) for engine in ("Cycles", "Neo")}
    values, counts = np.unique(a[a == b], return_counts=True)
    for value, n in sorted(zip(values, counts), key=lambda x: -x[1]):
        if not value or n < 16:
            continue
        stable = (a == value) & (b == value)
        ref = [x[stable] for x in groups["reference"]]
        if not np.any(pair(*ref)):
            continue
        for engine in ("Cycles", "Neo"):
            actual = [x[stable] for x in groups[engine]]
            row = error_budget(ref, actual)
            fraction = row["individual_rmse"]**2*n/(mse[engine]*a.size) if mse[engine] else None
            yield dict(material=names[value], engine=engine, foreground_mse_share=fraction, **row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    for name in ("high", "low", "neo"):
        parser.add_argument("--"+name, type=Path, nargs=2, required=True)
    args = parser.parse_args()
    csv_file(args.output, scores(args.high, args.low, args.neo))
