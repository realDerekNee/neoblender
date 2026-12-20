"""Equal-sample, raw linear d110 cross-check. No removal of bright pixels.

Arguments: material worktree, measurement root, directory of e8192 and
extra8192 Metal AOVs, output CSV. Two independent 8192-spp batches per stream.
"""
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

material, root, metal, output = map(Path, sys.argv[1:])
sys.path.insert(0, str(material.resolve() / "bench/material_nodes"))
from gates import assess

sources = {}
def read(path, aov=False):
    sources[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    if aov:
        assert tuple(np.fromfile(path, "<u4", count=2)) == (228, 128)
    image = np.fromfile(path, "<f4", offset=8 if aov else 0)
    image = image.reshape(3 if aov else 1, 128, 228, 3)[0].astype(float)
    assert np.isfinite(image).all()
    return image

blocks = []
for folder, seeds, tag, actual in (
    ("ref8192", (42, 83), "e8192", [117, 158]),
    ("ref8192x", (124, 165), "extra8192", [199, 240]),
):
    value, = [json.loads(line[7:]) for line in (metal / (tag + ".log")).read_text().splitlines()
              if line.startswith("RESULT ")]
    assert value["seeds"] == actual and value["denoiser"] == "none" and value["device"] == "metal"
    cycles = [read(root / folder / "base" / f"{s}.exr.Combined.f32") for s in seeds]
    neo = [read(metal / f"{tag}-{i}.aov", True) for i in range(2)]
    blocks.append(np.array(cycles + neo))
rows = []
for label, group in (("first", blocks[0]), ("next", blocks[1]), ("both", np.mean(blocks, axis=0))):
    a, b, x, y = group
    ref = (a + b) / 2
    scale = 100 / np.linalg.norm(ref)
    for version, image in (("A", x), ("B", y), ("mean", (x + y) / 2)):
        metrics = assess(a, b, image)
        raw = scale * np.linalg.norm(image - ref)
        rows.append(dict(batch=label, stream=version, spp_per_stream=16384 if label=="both" else 8192,
                         cycles_pair_pct=scale*np.linalg.norm(a-b), neo_pair_pct=scale*np.linalg.norm(x-y),
                         nrmse_pct=raw, **metrics, full=metrics["passed"] and metrics["local_diagnostic"] and raw<=6))
with output.open("w") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
output.with_suffix(".json").write_text(json.dumps(sources, indent=2) + "\n")
