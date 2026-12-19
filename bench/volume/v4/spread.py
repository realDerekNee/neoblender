"""Local reference variability. Run in Blender's Python on completed 256-spp linear batches."""

from pathlib import Path
import itertools
import csv, sys
import numpy as np
import OpenImageIO as oiio

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v2"))
from split import processor

oiio.attribute("threads", 2)


def display(z):
    data = np.array(z, dtype=np.float32, order="C", copy=True)
    processor.applyRGB(data)
    return np.rint(data.clip(0, 1) * 255.0).mean(axis=(0, 1))


def read(path):
    f = oiio.ImageInput.open(str(path))
    data = f.read_image(format=oiio.UINT8)[:, :, :3]
    f.close()
    return data


def analyze(out):
    rows = []
    for record in csv.DictReader((out / "surfaces.csv").open()):
        if record["version"] != "current":
            continue
        name = record["scene"]
        folder = Path("target/vol2/hero") / name
        native = read(Path("target/vol4/film") / name / "035.png")
        reference = read(folder / "reference-2048.png")
        prev = Path("target/vol3/film") / name / "035.png"
        v3 = read(prev) if prev.exists() else None
        stack = [np.load(folder / f"sample{k:03d}.npy", mmap_mode="r")[::-1] for k in range(8)]
        a = (native.astype(np.float32) - reference).reshape(90, 12, 160, 12, 3).mean(axis=(1, 3))
        y, x = np.unravel_index(abs(a[:, :, 0]).argmax(), a.shape[:2])
        targets = [
            ("max_channel", int(record["x"]), int(record["y"]), None),
            ("max_red", int(x * 12), int(y * 12), 0),
        ]
        if name == "crescent":
            targets.extend([("original", 744, 612, 0), ("lower", 780, 672, 0)])
        for label, x, y, channel in targets:
            crop = np.s_[y : y + 12, x : x + 12]
            region = np.array([s[crop] for s in stack], np.float64)
            mean = reference[crop].mean(axis=(0, 1))
            q = native[crop].mean(axis=(0, 1))
            assert np.max(abs(display(region.mean(axis=0)) - mean)) <= 0.15
            ch = int(np.argmax(abs(mean - q))) if channel is None else channel
            if label == "max_channel":
                assert abs(abs(mean[ch] - q[ch]) - float(record["worst"])) < 1e-4
            total = region.sum(axis=0)
            est = np.array([display((total - r) / 7)[ch] for r in region])
            # There are 35 unordered ways to form two disjoint halves.
            diffs = []
            for group in itertools.combinations(range(1, 8), 3):
                part = region[[0, *group]].sum(axis=0)
                diffs.append(abs(display(part / 4)[ch] - display((total - part) / 4)[ch]))
            rows.append(
                dict(
                    scene=name,
                    region=label,
                    x=x,
                    y=y,
                    channel="RGB"[ch],
                    previous=v3[crop][:, :, ch].mean() if v3 is not None else None,
                    native=q[ch],
                    ref2048=mean[ch],
                    bias=q[ch] - mean[ch],
                    min_1792=est.min(),
                    max_1792=est.max(),
                    jackknife_se=np.sqrt(7 / 8 * np.sum((est - est.mean()) ** 2)),
                    split_median=np.median(diffs),
                    split_max=np.max(diffs),
                )
            )
    with (out / "spread.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    analyze(Path(sys.argv[1]))
