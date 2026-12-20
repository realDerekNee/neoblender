"""Post-hoc diagnostic only, never used to select timings or change the acceptance test.
Blender Python and the same bundled OCIO setup as the original reference.
"""

from pathlib import Path
import csv, itertools, sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v4"))
from spread import display, read


def analyze(out, tag):
    rows = []

    def readrows(name):
        with (out / name).open() as f:
            return list(csv.DictReader(f))

    targets = {
        "stage": [("beam", 240, 132, "R")],
        "perfume": [("shoulder", 696, 384, "R")],
        "rose_feet": [("corner", 1320, 852, "RGB")],
        "crescent": [("facet", 744, 612, "R"), ("lower", 780, 672, "R"), ("R5 peak", 792, 732, "R")],
        "kite": [("base", 396, 1068, "R")],
        "lantern": [("rim", 948, 852, "B")],
    }
    full = readrows("quality.csv")
    full.extend({"scene": n, "frame": "36"} for n in ("rose_feet", "crescent", "kite", "lantern"))
    for r in full:
        n, i = r["scene"], int(r["frame"])
        d = Path("target/vol2/hero") / (n if i == 36 else f"v5-{n}-{i:02d}")
        before = read(Path("target/vol5/edition") / n / f"{i-1:03d}.png")
        after = read(Path("target/vol6") / tag / n / f"{i-1:03d}.png")
        ref = read(d / "reference-2048.png")
        tests = [("post_selected", int(r["x"]), int(r["y"]), r["channel"])] if "x" in r else []
        if i == 36:
            tests.extend(targets.get(n, []))
        stack = [np.load(d / f"sample{k:03d}.npy", mmap_mode="r")[::-1] for k in range(8)]
        for name, x, y, channels in tests:
            roi = np.s_[y : y + 12, x : x + 12]
            patch = np.array([s[roi] for s in stack], np.float64)
            total = patch.sum(0)
            mean = ref[roi].mean((0, 1))
            assert abs(display(total / 8) - mean).max() < 0.05
            splits = []
            for group in itertools.combinations(range(1, 8), 3):
                a = patch[[0, *group]].sum(0)
                splits.append(abs(display(a / 4) - display((total - a) / 4)))
            splits = np.array(splits)
            assert splits.shape == (35, 3)
            for ch in channels:
                j = "RGB".index(ch)
                old = before[roi][..., j].mean() - mean[j]
                err = after[roi][..., j].mean() - mean[j]
                if name == "post_selected":
                    assert abs(err - float(r["worst"])) < 1e-4
                rows.append(
                    dict(
                        scene=n,
                        frame=i,
                        label=name,
                        x=x,
                        y=y,
                        channel=ch,
                        R5=old,
                        R6=err,
                        median_split=np.median(splits[:, j]),
                        max_split=splits[:, j].max(),
                        outside=abs(err) > splits[:, j].max(),
                    )
                )
    with (out / "tiles.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    analyze(Path(sys.argv[1]), sys.argv[2])
