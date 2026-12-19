"""Count actual Blender nodes by group occurrence and validate socket traversal."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from composite import composite, histogram


def check(graph):
    """Deterministic graph smoke test only. Does not measure render or color accuracy."""
    rng = np.random.default_rng(37)
    passes = {}
    for row in graph["layers"]:
        if row["enabled"]:
            for name, dim in (("Combined", 4), ("Emission", 3), ("Ambient Occlusion", 3), ("Depth", 1)):
                passes[row["name"] + "." + name] = rng.random((48, 96, dim), dtype=np.float32)
    visited = Counter()
    image = composite(graph, passes, visited)
    if not np.isfinite(image).all() or image.shape != (48, 96, 4):
        raise ValueError("invalid smoke output")
    return visited


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("graphs", nargs="+", help="project=graph.json")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    counts = {}
    for entry in args.graphs:
        name, path = entry.split("=", 1)
        graph = json.loads(Path(path).read_text())
        counts[name] = histogram(graph["graph"]) if graph["compositing"] else Counter()
        print(
            name,
            len(counts[name]),
            "node types,",
            sum(counts[name].values()),
            "nodes,",
            sum(check(graph).values()),
            "evaluated outputs",
        )
    total = sum(counts.values(), Counter())
    with args.out.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["node", "total", *counts])
        for key, n in sorted(total.items(), key=lambda row: (-row[1], row[0])):
            writer.writerow([key, n, *[c[key] for c in counts.values()]])


if __name__ == "__main__":
    main()
