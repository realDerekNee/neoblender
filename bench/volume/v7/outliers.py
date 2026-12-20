"""Diagnostic of the discarded batch's completed first image. No timing or speed."""

from pathlib import Path
from slot import base
from evidence import load, table, plate
from inspect_stages import W, patch
from PIL import Image
from scipy.ndimage import gaussian_filter
import numpy as np, sys


def compare(out):
    dev = "take/perfume/030.png"
    run = base / "supported/take/perfume"
    assert any(x["name"] == "030" for x in load(run / "cost.jsonl"))
    paths = [base / k / dev for k in ("tiers", "port6", "supported")]
    assert len({p.with_suffix(".nb").read_bytes() for p in paths}) == 1
    table_rows = []
    rows = []
    w, h = 244, 124
    for label, x, y in (("fog", 286, 302), ("glass", 866, 485), ("body", 720, 690)):
        row = []
        for j, p in enumerate(paths):
            z = patch(p, x, y, w, h)
            im = Image.fromarray(z.astype("uint8")).resize((w * 2, h * 2), Image.Resampling.NEAREST)
            f = run / f"{label}-{j}.png"
            im.save(f)
            row.append((f, ["F31     /    1080p", f"x {x}    y {y}", "原图裁切    /    200%"][j], None))
            if label == "glass":
                z = patch(p, 976, 494, 40, 104)
            lum = z @ W
            hp = lum - gaussian_filter(lum, 1.1)
            table_rows.append(
                dict(
                    file=p,
                    scene=label,
                    x=976 if label == "glass" else x,
                    y=494 if label == "glass" else y,
                    w=z.shape[1],
                    h=z.shape[0],
                    strong=int((hp >= 45).sum()),
                    p98=np.percentile(lum, 98),
                    std=hp.std(),
                    mean=lum.mean(),
                )
            )
        rows.append(row)
    table(out / "proof/r6-product/diagnostic.csv", table_rows)
    dst = out / "support-200.png"
    plate(
        dst,
        "香水    /    孤立亮点与玻璃反光",
        "同一开发帧    ·    最近邻放大两倍    ·    中列来自超时批次已保存的第一帧，仅定位问题，不计时",
        ["移植前    /    90b81a0", "物理 R6    /    f47e883", "物理 R6    /    5273f85"],
        rows,
        (2 * w, 2 * h),
    )
    with Image.open(dst) as f:
        for a, row in enumerate(rows):
            for b, (path, _, _) in enumerate(row):
                left, top = 40 + b * (w * 2 + 16), 170 + a * (h * 2 + 74)
                assert (
                    f.crop((left, top, left + w * 2, top + h * 2)).tobytes() == Image.open(path).tobytes()
                )


if __name__ == "__main__":
    compare(Path(sys.argv[1]))
