"""Use Blender's bundled Python. Inspect the center on the original 1080p raster."""

from pathlib import Path
import sys, csv
import numpy as np
import OpenImageIO as oiio


def read(path):
    f = oiio.ImageInput.open(str(path))
    assert f is not None
    try:
        i = 0
        layers = {}
        while f.seek_subimage(i, 0):
            spec = f.spec()
            assert spec.width == 96 and spec.height == 96
            key = spec.channelnames[0].split(".")[1]
            tile = f.read_image(format=oiio.FLOAT)[42:54, 42:54, :3].astype("f8")
            assert tile.shape[:2] == (12, 12) and np.isfinite(tile).all()
            layers[key] = tile
            i += 1
    finally:
        f.close()
    data = {"Combined": layers["Combined"]}
    for term in ("Glossy", "Transmission", "Volume"):
        for depth in ("Direct", "Indirect"):
            key = f"{term} {depth}"
            data[key] = layers[key] * (1.0 if term == "Volume" else layers[f"{term} Color"])
    data["Other"] = 2 * data["Combined"] - sum(data.values())
    return data


out = Path(sys.argv[1])
rows = []
for name, c in [("rose_feet", 1), ("crescent", 0), ("stage", 0)]:
    for mode in ["default", "march", "clamp1", "clamp4", "clamp20", "clamp0"]:
        path = Path("target/vol5/parts/cycles") / name / (mode + ".exr")
        data = read(path)
        for j, channel in enumerate("RGB"):
            item = {k: v[:, :, j].mean() for k, v in data.items()}
            rows.append(dict(scene=name, mode=mode, channel=channel, **item))
            if c == j:
                print(name, mode, " ".join(f"{x:.5f}" for x in item.values()))
with (out / "passes.csv").open("w") as f:
    w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
