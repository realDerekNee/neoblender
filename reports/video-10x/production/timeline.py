"""Show all 239 frame transitions separately from the sparse reference tests."""

import csv
import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compare import BG, GOLD, GREY, TEAL, WHITE, label


out = Path(__file__).resolve().parent


def draw(classroom):
    image = Image.new("RGB", (1540, 910), BG)
    g = ImageDraw.Draw(image)
    label(g, (42, 52), "成片逐帧检查    /    与原版 64 spp 的亮度变化差", 34, WHITE, bold=True)
    label(g, (1494, 52), "24 FPS    /    10 s", 23, TEAL, right=True, mono=True)
    label(
        g, (42, 114), "每条曲线包含 239 对相邻帧。竖线是原版每 20 帧的分段边界，圆点标出最大差异。", 22, GREY
    )
    left, right = 264, 1490
    for j, (scene, name, method) in enumerate(
        [("classroom", "教室", classroom), ("monster", "床下怪物", "pool"), ("motion", "漆球", "cut16")]
    ):
        with (out / f"{scene}-sequence.csv").open() as f:
            rows = [r for r in csv.DictReader(f) if r["method"] == method and int(r["frame"])]
        vals = [float(r["vs_base64_tmae"]) for r in rows]
        assert len(vals) == 239
        top = 180 + j * 224
        high = max(vals)
        peak = vals.index(high)
        label(g, (42, top + 21), name, 30, bold=True)
        label(g, (42, top + 78), f"均值  {sum(vals) / len(vals):.3f}", 21, TEAL)
        label(g, (42, top + 119), f"峰值  {high:.3f}   F{peak + 1}", 19, GOLD)

        def x(i):
            return left + round((i - 1) * (right - left) / 238)

        for frame in range(20, 240, 20):
            g.line((x(frame), top, x(frame), top + 138), "#354451", 1)
        pts = [(x(i + 1), top + 138 - round(128 * v / high)) for i, v in enumerate(vals)]
        g.line((left, top + 138, right, top + 138), "#50606d", 2)
        g.line(pts, TEAL, 3)
        u, v = pts[peak]
        g.ellipse((u - 6, v - 6, u + 6, v + 6), GOLD)
        for i in [1, 60, 120, 180, 239]:
            label(g, (x(i) - 16, top + 164), f"{i:03}", 17, GREY, mono=True)
    label(
        g,
        (42, 865),
        "横轴为后一帧的帧号。每行从零到本行峰值单独缩放，单位为 8 位灰阶。两片间的差异不能替代独立参考。",
        21,
        GREY,
    )
    image.save(out / "timeline.png")


if __name__ == "__main__":
    draw(sys.argv[1])
