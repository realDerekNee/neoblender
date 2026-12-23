"""Score AgX RGB directly against the same Cycles image for both engines."""

import csv
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter

root = Path("target/vol")


def pixels(path):
    return np.array(Image.open(path).convert("RGB"), dtype=float) / 255


def metrics(x, y):
    def mean(t):
        return uniform_filter(t, (7, 7, 1))

    mx, my = mean(x), mean(y)
    xx, yy, xy = (
        a * (49 / 48) for a in (mean(x * x) - mx * mx, mean(y * y) - my * my, mean(x * y) - mx * my)
    )
    sim = (2 * mx * my + 0.01**2) * (2 * xy + 0.03**2) / ((mx * mx + my * my + 0.01**2) * (xx + yy + 0.03**2))
    delta = x - y

    def psnr(diff):
        return round(float(-10 * np.log10(max(np.mean(diff**2), 1e-16))), 3)

    energy = yy.mean(axis=2).ravel()
    top = np.argpartition(energy, -len(energy) // 10)[-len(energy) // 10 :]
    return dict(
        psnr=psnr(delta),
        ssim=round(float(sim[3:-3, 3:-3].mean()), 6),
        detail=psnr(delta.reshape(-1, 3)[top]),
        outliers=int((abs(delta).max(axis=2) > 24 / 255).sum()),
    )


def score(names, tags, ref="cyhi", spp=4096):
    for scene in names:
        y = pixels(root / ref / f"{scene}_{spp}spp.png")
        for tag in tags:
            for line in (root / tag / "times.jsonl").read_text().splitlines():
                r = json.loads(line)
                if r["scene"] != scene:
                    continue
                x = pixels(root / tag / Path(r["png"]).name)
                yield dict(
                    scene=scene,
                    tag=tag,
                    spp=r["spp"],
                    warm=round(r["warm_ms"], 3) if r["warm_ms"] else None,
                    first=round(r["first_ms"], 3),
                    **metrics(x, y),
                )


if __name__ == "__main__":
    name, scenes, tags = sys.argv[1:4]
    rows = list(score(scenes.split(","), tags.split(",")))
    with (root / (name + ".csv")).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
