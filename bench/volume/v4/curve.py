"""Plot measured render times. Points are ordered by frame, dots denote lease starts."""

import csv, sys, math
from pathlib import Path
from PIL import Image, ImageDraw
from sheets import font
from capture import film
from compare import products
from pictures import labels


def sheet(out, names):
    def read(name):
        with (out / (name + ".csv")).open() as f:
            return list(csv.DictReader(f))

    times = read("sequence")
    stats = read("cost")
    ink, dim, grid, previous, current = "#f2f5fb", "#a5b5c9", "#2a3747", "#e2a274", "#76e7d7"
    img = Image.new("RGB", (1700, 201 + len(names) * 327), "#0d1118")
    draw = ImageDraw.Draw(img)

    def label(x, y, text, size=20, color=ink, bold=False, anchor="la"):
        draw.text((x, y), text, fill=color, font=font(size, bold), anchor=anchor)

    label(48, 32, "三支产品片    /    每帧实测耗时", 37, bold=True)
    label(
        48,
        94,
        "1920 × 1080    ·    每片 60 帧    ·    包含重建和显示变换    ·    圆点标记每批第一帧    ·    各行纵轴独立，单位为秒",
        20,
        dim,
    )
    for x, txt, c in [(1314, "第三轮", previous), (1496, "第四轮", current)]:
        draw.line((x, 56, x + 48, 56), fill=c, width=3)
        draw.ellipse((x + 20, 52, x + 28, 60), fill=c)
        label(x + 63, 41, txt, 23, c)
    for i, name in enumerate(names):
        vals = [q for q in times if q["scene"] == name]
        assert [int(q["frame"]) for q in vals] == list(range(1, 61))
        left, right = 462, 1632
        t = 163 + 327 * i
        bottom, top = t + 236, t + 42
        draw.line((46, t - 8, 1654, t - 8), fill=grid, width=2)
        with Image.open(film / name / "035.png") as im:
            img.paste(im.convert("RGB").resize((320, 180), Image.Resampling.LANCZOS), (48, t + 64))
        label(48, t + 15, labels[name], 27, ink, True)

        def main(group):
            return next(q for q in stats if q["scene"] == name and q["group"] == group)

        a, w = main("all"), main("both_warm")
        label(
            48,
            t + 256,
            f"均值  {float(a['old_average']):.3f}  →  {float(a['average']):.3f} 秒",
            20,
            current,
        )
        label(
            left,
            t + 260,
            f"平均用时变化   {float(a['mean_change_pct']):+.2f}%           两版均已预热的 {w['count']} 帧   {float(w['mean_change_pct']):+.2f}%           P95   {float(a['old_p95']):.3f}  →  {float(a['p95']):.3f} 秒",
            20,
            dim,
        )
        values = [float(v[key]) for v in vals for key in ["old_total", "total"]]
        high = math.ceil((max(values) + 0.03) * 10) / 10
        low = math.floor((min(values) - 0.03) * 10) / 10

        def y(z):
            return (high - z) / (high - low) * (bottom - top) + top

        def x(k):
            return left + (right - left) * (k - 1) / 59

        for tick in (low, (low + high) * 0.5, high):
            draw.line((left, y(tick), right, y(tick)), fill=grid, width=2)
            label(left - 16, y(tick), f"{tick:.2f}", 18, dim, anchor="rm")
        for k in [1, 10, 20, 30, 36, 40, 50, 60]:
            draw.line((x(k), top, x(k), bottom), fill=grid, width=1)
            label(x(k), t + 19, str(k), 17, ink if k == 36 else dim, anchor="ma")
        for prefix, c in [("old_", previous), ("", current)]:
            points = [(x(int(v["frame"])), y(float(v[prefix + "total"]))) for v in vals]
            draw.line(points, fill=c, width=2)
            for (u, z), item in zip(points, vals):
                if item[prefix + "first"] == "True":
                    draw.ellipse((u - 4, z - 4, u + 4, z + 4), fill=c)
    img.save(out / "frame-cost.png")


if __name__ == "__main__":
    sheet(Path(sys.argv[1]), sys.argv[2:] or products)
