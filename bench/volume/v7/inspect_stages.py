from pathlib import Path
import csv, sys, subprocess
from slot import base, v
from references import key, root, bp
from evidence import table
from PIL import Image
import numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter

W = np.array([0.2126, 0.7152, 0.0722])
glass = {
    ("perfume", 6): (980, 417, 46, 120),
    ("perfume", 31): (976, 494, 40, 104),
    ("perfume", 36): (976, 494, 40, 104),
    ("crescent", 36): (792, 732, 12, 12),
}


def patch(p, x, y, w, h):
    return np.asarray(Image.open(p).crop((x, y, x + w, y + h)).convert("RGB"), float)


def inspect(tag):
    folder = base / tag / "probe"
    files = sorted(folder.glob("*.npz"))
    waiting = [p for p in files if not p.with_suffix(".display.npy").exists()]
    if waiting:
        subprocess.run([bp, v / "ocio_stages.py", *waiting], check=True)
    rows = []
    for p in files:
        n, i = p.stem.split("-")
        f = int(i)
        d = root / "hero" / key(n, f)
        part = np.load(p)
        ax, ay, aw, ah = part["xywh"]
        ss = part["spp"]
        if n == "phone":
            r = next(
                r
                for r in csv.DictReader(open("reports/renderer-volume/round6/proof/detail.csv"))
                if r["scene"] == n and int(r["frame"]) == f
            )
            xywh = [(int(r["peak_tile_x"]), int(r["peak_tile_y"]), 24, 24), (800, 164, 456, 216)]
        else:
            xywh = [glass[n, f]] + ([(696, 384, 12, 12)] if n == "perfume" and f == 36 else [])
        for x, y, w, h in xywh:
            roi = np.s_[y - ay : y - ay + h, x - ax : x - ax + w]
            imgs = np.load(p.with_suffix(".display.npy"), mmap_mode="r")[:, roi[0], roi[1]]
            ref = patch(d / "reference-2048.png", x, y, w, h)
            pic = patch(p.with_suffix(".png"), x, y, w, h)
            crop = ss[roi]
            pos = dict(
                scene=n,
                frame=f,
                x=x,
                y=y,
                w=w,
                h=h,
                refined=float((crop > 80).mean()),
                spp=float(crop.mean()),
            )
            print(n, f, x, "refined", round(pos["refined"], 4), end=" ")
            for stage, img in zip(["Cycles", "R6", "oidn", "25", "50", "75", "raw"], [ref, pic, *imgs]):
                lum = img @ W
                row = dict(
                    **pos,
                    stage=stage,
                    mean=float(lum.mean()),
                    biasR=float((img[:, :, 0] - ref[:, :, 0]).mean()),
                    rms=float(np.mean((img - ref) ** 2) ** 0.5),
                    hf=float((lum - gaussian_filter(lum, 1.1)).std()),
                    peak98=float(np.percentile(lum, 98)),
                    peak200=int((lum >= 200).sum())
                )
                rows.append(row)
                if n == "phone":
                    print(round(row["rms"], 2), end=" ")
                elif h == 12:
                    print(round(row["biasR"], 2), end=" ")
                else:
                    print(round(row["hf"], 2), int(row["peak98"]), row["peak200"], end=" | ")
            print()
    if rows:
        table(folder / "stages.csv", rows)


if __name__ == "__main__":
    inspect(sys.argv[1])
