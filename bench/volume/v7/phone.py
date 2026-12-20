"""Separate sampling allocation from denoising on the pre-existing R6 worst tiles."""

from pathlib import Path
from inspect_stages import base, patch, root, key, table, W
import csv, sys, numpy as np


def measure(out, variant=None):
    folder = base / "baseline/probe"
    locations = []
    with open("reports/renderer-volume/round6/proof/detail.csv") as src:
        rows = list(csv.DictReader(src))
    with open("reports/renderer-volume/round6/proof/halves.csv") as src:
        halves = list(csv.DictReader(src))
    margins = {
        (r["frame"], r["target"]): float(r["detail"]) - float(r["other_detail"])
        for r in halves
        if r["scene"] == "phone"
    }
    for i in (16, 21, 26, 31, 60, 36):
        r = min(
            (a for a in rows if a["scene"] == "phone" and int(a["frame"]) == i),
            key=lambda a: margins[str(i), a["target"]],
        )
        x, y = int(r["peak_tile_x"]), int(r["peak_tile_y"])
        p = folder / f"phone-{i}.npz"
        data = np.load(p)
        ax, ay, *_ = data["xywh"]
        pos = np.s_[y - ay : y - ay + 24, x - ax : x - ax + 24]
        samples = data["spp"][pos]
        pics = np.load(p.with_suffix(".display.npy"), mmap_mode="r")
        raw = pics[-1][pos].astype(float)
        clean = pics[0][pos].astype(float)
        ref = root / "hero" / key("phone", i)
        target = patch(ref / "reference-2048.png", x, y, 24, 24)
        a = patch(ref / "reference-1024.png", x, y, 24, 24)
        b = patch(ref / "holdout.png", x, y, 24, 24)
        before = patch(base.parent / "vol6/final/phone" / f"{i-1:03d}.png", x, y, 24, 24)
        bad = abs(before - target).max(2) > 8
        rms = lambda m: float(np.mean((m - target) ** 2) ** 0.5)
        hot = np.unravel_index(abs(before - target).max(2).argmax(), (24, 24))
        record = dict(
            frame=i,
            x=x,
            y=y,
            refined_pixels=int((samples == 640).sum()),
            exceed_8=int(bad.sum()),
            refined_exceed_8=int(np.sum(bad & (samples == 640))),
            raw_rmse=rms(raw),
            oidn_rmse=rms(clean),
            r6_rmse=rms(before),
            max_error_x=int(x + hot[1]),
            max_error_y=int(y + hot[0]),
            actual_samples=int(samples[hot]),
        )
        images = dict(cycles_a=a, cycles_b=b, cycles=target, raw=raw, oidn=clean, r6=before)
        if variant and (variant / "phone" / f"{i-1:03d}.png").exists():
            images["r7"] = patch(variant / "phone" / f"{i-1:03d}.png", x, y, 24, 24)
            record["r7_rmse"] = rms(images["r7"])
        for k, m in images.items():
            record[k + "_y"] = float(m[hot] @ W)
        locations.append(record)
    if variant:
        for r in locations:
            r.setdefault("r7_rmse", None)
            r.setdefault("r7_y", None)
    table(out / "phone-edges.csv", locations)
    print(
        "bad/refined",
        sum(r["exceed_8"] for r in locations[:5]),
        sum(r["refined_exceed_8"] for r in locations[:5]),
    )
    for r in locations:
        print(
            r["frame"],
            r["x"],
            r["y"],
            r["refined_pixels"],
            r["exceed_8"],
            round(r["r6_rmse"], 3),
            r.get("r7_rmse"),
        )


if __name__ == "__main__":
    measure(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else None)
