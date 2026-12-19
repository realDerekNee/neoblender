"""Measure the sensitivity of the reference on the exact failing blocks.
Use Blender's Python. Only reads completed, linear batches and native PNGs.
"""

from pathlib import Path
import csv
import sys
import numpy as np
import OpenImageIO as oiio

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v2"))
from split import processor

out = Path(sys.argv[1])
rows = []


def display(z):
    data = np.ascontiguousarray(z, dtype=np.float32)
    processor.applyRGB(data)
    return np.rint(data.clip(0, 1) * 255.0).mean(axis=(0, 1))


for record in csv.DictReader((out / "spatial.csv").open()):
    if record["pair"] != "current":
        continue
    name = record["scene"]
    ref = Path("target/vol2/hero") / name
    x, y = int(record["x"]), int(record["y"])
    im = oiio.ImageInput.open(str(out / (name + ".png")))
    native = im.read_image(format=oiio.UINT8)[y : y + 12, x : x + 12, :3].mean(axis=(0, 1))
    im.close()
    stack = np.array(
        [
            np.load(ref / f"sample{k:03d}.npy", mmap_mode="r")[::-1][y : y + 12, x : x + 12]
            for k in range(8)
        ],
        dtype=np.float64,
    )
    baseline = display(stack.mean(axis=0))
    k = int(np.argmax(abs(baseline - native)))
    estimates = np.array([display((stack.sum(axis=0) - s) / 7) for s in stack])
    d = estimates[:, k]
    rows.append(
        dict(
            scene=name,
            x=x,
            y=y,
            channel="RGB"[k],
            native=native[k],
            ref2048=baseline[k],
            min_leave_one_out_1792=d.min(),
            max_leave_one_out_1792=d.max(),
            jackknife_se=np.sqrt(7 / 8 * np.sum((d - d.mean()) ** 2)),
        )
    )
with (out / "patch_spread.csv").open("w") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
