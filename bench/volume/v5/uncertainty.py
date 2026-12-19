"""Blender's Python. Tile uncertainty from all 35 balanced reference splits."""

from edition import current as output_folder
from pathlib import Path
import sys, csv, itertools
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v4"))
from spread import display, read

out = Path(sys.argv[1])
points = {
    "stage": [("beam", 240, 132, 0)],
    "perfume": [("shoulder", 696, 384, 0)],
    "crescent": [("original", 744, 612, 0), ("lower", 780, 672, 0)],
    "lantern": [("rim", 948, 852, 2)],
    "kite": [("base", 396, 1068, 0)],
    "rose_feet": [("corner", 1320, 852, 1)],
}
rows = []
for record in csv.DictReader((out / "quality.csv").open()):
    if record["version"] != "R5":
        continue
    n = record["scene"]
    i = int(record["frame"])
    prefix = n if i == 36 else f"v5-{n}-{i:02d}"
    path = Path("target/vol2/hero") / prefix
    prev, cur = [
        read(Path("target") / base / ("film" if base == "vol4" else output_folder) / n / f"{i-1:03d}.png")
        for base in ("vol4", "vol5")
    ]
    ref = read(path / "reference-2048.png")
    tests = [("post_selected", int(record["x"]), int(record["y"]), "RGB".index(record["channel"]))]
    if i == 36:
        tests.extend(points.get(n, []))
    stack = [np.load(path / f"sample{j:03d}.npy", mmap_mode="r")[::-1] for j in range(8)]
    for label, x, y, ch in tests:
        area = np.s_[y : y + 12, x : x + 12]
        patch = np.array([s[area] for s in stack], np.float64)
        total = patch.sum(0)
        q = ref[area][:, :, ch].mean()
        assert abs(display(total / 8.0)[ch] - q) < 0.05
        prev_err = prev[area][:, :, ch].mean() - q
        err = cur[area][:, :, ch].mean() - q
        splits = []
        for group in itertools.combinations(range(1, 8), 3):
            a = patch[[0, *group]].sum(0)
            splits.append(abs((display(a / 4.0) - display((total - a) / 4.0))[ch]))
        assert len(splits) == 35
        if label == "post_selected":
            assert abs(err - float(record["worst"])) < 1.0e-4
        rows.append(
            dict(
                scene=n,
                frame=i,
                region=label,
                x=x,
                y=y,
                channel="RGB"[ch],
                r4=prev_err,
                r5=err,
                median_split=np.median(splits),
                max_split=max(splits),
                larger_than_splits=abs(err) > max(splits),
            )
        )
with (out / "spread.csv").open("w") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
