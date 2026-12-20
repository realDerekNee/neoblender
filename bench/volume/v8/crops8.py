"""Unretouched integer-pixel comparisons and separate measurements of grain and mottling."""

from session8 import base
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
from evidence import plate, table
from inspect_stages import W, patch
from PIL import Image
from references import root, key
import sys

work = base / "proof"
work.mkdir(exist_ok=True)
past = base.parent / "vol7"
areas = (("背景薄雾", 286, 302), ("玻璃竖边", 866, 485), ("瓶身", 720, 690))


def hero(n, i, file="reference-2048.png"):
    return root / "hero" / key(n, i) / file


def crop(out, title, legend, cols, regions, ref, size=(244, 124)):
    rows = []
    stats = []
    w, h = size
    for section, x, y in regions:
        row = []
        r = patch(ref, x, y, w, h)
        for j, (label, p) in enumerate(cols):
            z = patch(p, x, y, w, h)
            im = Image.fromarray(z.astype("uint8")).resize((2 * w, 2 * h), Image.Resampling.NEAREST)
            f = work / (out.stem + f"-{x}-{y}-{j}.png")
            im.save(f)
            row.append((f, [section, f"x {x}    y {y}", "原始裁切    /    200%"][j], None))
            sub = np.s_[9:113, 110:150] if section == "玻璃竖边" else np.s_[:, :]
            g = z[sub] @ W
            difference = g - r[sub] @ W
            residual = g - gaussian_filter(g, 1.1)
            low = gaussian_filter(difference, 4.0)
            medium = gaussian_filter(difference, 1.1) - low
            stats.append(
                dict(
                    region=section,
                    engine=label,
                    file=p,
                    mean=g.mean(),
                    bias=difference.mean(),
                    strong=int((residual >= 45).sum()),
                    std_hp=residual.std(),
                    mid_err_std=medium.std(),
                    low_err_std=low.std(),
                    crop_red=z[sub][..., 0].mean(),
                    target_red=r[sub][..., 0].mean(),
                )
            )
        rows.append(row)
    table(out.parent / "proof" / (out.stem + ".csv"), stats)
    plate(out, title, legend, [c[0] for c in cols], rows, (2 * w, 2 * h))
    with Image.open(out) as im:
        for i, row in enumerate(rows):
            for j, (f, _, _) in enumerate(row):
                x = 40 + j * (2 * w + 16)
                y = 170 + i * (2 * h + 74)
                assert im.crop((x, y, x + 2 * w, y + 2 * h)).tobytes() == Image.open(f).tobytes()


def bottle(tag, out):
    (out / "proof").mkdir(exist_ok=True, parents=True)
    prev = [past / k / "take/perfume/030.png" for k in ("tiers", "port6", "supported")]
    new = base / tag / "study/perfume/030.png"
    ref = hero("perfume", 31)
    assert len({p.with_suffix(".nb").read_bytes() for p in [*prev, new]}) == 1
    current = ("第八轮    /    按 .blend 对齐", new)
    cropargs = (areas, ref)
    crop(
        out / "support-200.png",
        "香水    /    同一帧逐像素对照",
        "第 31 帧    ·    1920 × 1080    ·    固定窗口最近邻两倍    ·    左侧两列为上一轮存图，仅用于排查",
        [("无钳制    /    f47e883", prev[1]), ("已撤回    /    5273f85", prev[2]), current],
        *cropargs,
    )
    crop(
        out / "reference-200.png",
        "香水    /    背景、反光和瓶身",
        "第 31 帧    ·    同一曝光与 AgX    ·    不做锐化、插值或色彩修正",
        [("移植前    /    90b81a0", prev[0]), current, ("Cycles    /    2048 spp", ref)],
        *cropargs,
    )
    crop(
        out / "detail-200.png",
        "香水    /    降噪与竖边闪光",
        "第 31 帧    ·    左侧 Cycles 使用自适应和高质量 OIDN    ·    右侧为 8 组线性均值",
        [
            ("Cycles    /    128 上限", base / "ladder/perfume-31-0128-100.png"),
            current,
            ("Cycles    /    2048 spp", ref),
        ],
        *cropargs,
    )


if __name__ == "__main__":
    bottle(sys.argv[1], Path(sys.argv[2]))
