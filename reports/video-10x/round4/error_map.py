"""Render spatial error statistics, using the same register as classroom-regions.csv."""

import numpy as np
from PIL import Image, ImageDraw

from capture import here, tmp, frames
from analyze import take, attempts, reference, movie, luma
from compare import label, BG, WHITE, GREY, GOLD, TEAL


def error(frame, ref):
    return abs(luma(frame.astype("f") - ref)).reshape(135, 8, 240, 8).mean(axis=(1, 3))


def chart():
    page = Image.new("RGB", (1920, 1328), BG)
    d = ImageDraw.Draw(page)
    label(d, (28, 44), "Classroom   /   原版之外还剩多少误差", 32, WHITE, bold=True)
    label(d, (1892, 43), "8 × 8 像素分块    ·    仅指定三帧", 21, GREY, right=True)
    specs = [
        ("reproject", "二次命中筛选，无补样"),
        ("auto", "自动补样，标准预算"),
        ("dense", "自动补样，高预算"),
    ]
    for j, (_, title) in enumerate(specs):
        label(d, (26 + j * 632, 96), title, 22, WHITE, bold=True)
    folder = tmp / "classroom-film"
    logs = attempts(folder)
    for t, i in enumerate(frames):
        ref = reference("classroom", i).astype("f")
        original = error(take(movie("classroom", "base"), i), ref)
        for j, (budget, _) in enumerate(specs):
            x, y = 24 + j * 632, 119 + 372 * t
            (row,) = [r for r in logs if r["probe"] == budget and r["first"] == i and not r["errors"]]
            diff = error(take(folder / row["file"], 0), ref) - original
            colors = np.array([[25, 35, 47], [121, 65, 68], [237, 94, 76], [255, 184, 99], [255, 242, 163]])
            levels = [0.0, 1.0, 2.0, 4.0, 8.0]
            heat = np.stack([np.interp(diff, levels, c) for c in colors.T], axis=2).astype("uint8")
            area = Image.fromarray(heat).resize((608, 342), Image.Resampling.NEAREST)
            a = ImageDraw.Draw(area)
            for u, v, w, h, _ in row["surveys"][0]["regions"]:
                a.rectangle(
                    (u * 608 / 1920, v * 342 / 1080, (u + w) * 608 / 1920 - 1, (v + h) * 342 / 1080 - 1),
                    outline=TEAL,
                    width=1,
                )
            a.line((0, 203, 607, 203), GREY, 1)
            a.line((471, 0, 471, 203), GREY, 1)
            a.rectangle((0, 0, 86, 34), fill=BG)
            label(a, (8, 17), f"F{i:03}", 20, WHITE, mono=True)
            page.paste(area, (x, y))
    for k, desc in enumerate(["≤0", "+1", "+2", "+4", "≥8"]):
        left = 24 + k * 100
        d.rectangle((left, 1247, left + 28, 1268), fill=tuple(colors[k]))
        label(d, (left + 36, 1258), desc, 18, WHITE)
    label(
        d,
        (557, 1258),
        "亮度 MAE 相比原版增加的灰阶数。青色框为追踪窗口，灰线标出前排和右窗评分边界。",
        20,
        GREY,
    )
    label(
        d,
        (24, 1300),
        "三列均以同一张独立 256 spp 图为参考。亮斑集中在窗口之外时，单独提高窗口内的采样数帮助有限。",
        19,
        GOLD,
    )
    page.save(here / "classroom-errors.png")


if __name__ == "__main__":
    chart()
