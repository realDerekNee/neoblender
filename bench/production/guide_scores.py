"""Score an unchanged radiance plane under three OIDN guide policies."""

import argparse
import csv
import numpy as np
from PIL import Image
from score import ROOT, SCENES, quality, independent_mse
from pathlib import Path


def scores(rows, scene, variant, source, engine, spp, index):
    ref = ROOT / scene / source
    folder = ROOT / scene / variant
    high = Image.open(ref / f"{engine}_512r.png")
    halves = [
        np.asarray(Image.open(ref / f"{engine}_512r.{k}.png").convert("RGB"), np.float32) for k in ("a", "b")
    ]
    for label in ["raw", "rgb", "albedo", "both", "actual"]:
        if label == "actual" and index != 0:
            continue
        path = (
            ref / f"{engine}_{spp}.png"
            if label == "actual"
            else folder / f"{engine}_probe{spp}-{index}-{label}.png"
        )
        im = Image.open(path)
        psnr, ssim, detail = quality(im, high)
        mse = independent_mse(im, *halves)
        rows.append(
            dict(
                scene=scene,
                engine=engine,
                guide=label,
                seed_index=index,
                psnr=psnr,
                ssim=ssim,
                detail=detail,
                split_mse=mse,
            )
        )
        print(
            scene, engine, label, round(psnr, 2), round(ssim, 4), round(detail, 2), round(mse, 2), flush=True
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("variant")
    p.add_argument("source")
    p.add_argument("csv", type=Path)
    p.add_argument("--scenes", nargs="+", default=list(SCENES))
    p.add_argument("--spp", default=32, type=int)
    p.add_argument("--seeds", default=1, type=int, choices=[1, 2])
    a = p.parse_args()
    rows = []
    for scene in a.scenes:
        for engine in ("cycles", "neo"):
            for i in range(a.seeds):
                scores(rows, scene, a.variant, a.source, engine, a.spp, i)
    with a.csv.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0])
        out.writeheader()
        out.writerows(rows)
