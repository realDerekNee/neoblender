"""Draw boxes on a separate locator only; the adjacent 200% crops remain untouched."""

from pathlib import Path
import csv, sys
from PIL import Image, ImageDraw
from audit import crops
from evidence import font
from references import base, root
from convergence import points


def make(out, tag):
    with (out / "linear.csv").open() as f:
        readings = list(csv.DictReader(f))
    sheet = Image.new("RGB", (1816, 1024), "#10151b")
    g = ImageDraw.Draw(sheet)

    def label(x, y, text, size=19, fg="#d6dce4", bold=False):
        g.text((x, y), text, font=font(size, bold), fill=fg)

    label(32, 22, "同一位置的透射与反光", 32, "#f5f6fa", True)
    label(
        32, 76, "彩框只标在定位图上。右侧三图均保留实际成片色值。下方百分比来自未降噪 2048 spp 线性能量。", 20
    )
    for j, name in enumerate(
        ["测量位置   /   12 × 12 像素", "第五轮    176 spp", "第六轮    176 spp", "Cycles    2048 spp"]
    ):
        label(32 + 444 * j, 128, name, 20, "#a0e6d4", True)
    for j, (n, txt) in enumerate([("rose_feet", "异形瓶右脚"), ("perfume", "香水左肩")]):
        x, y, c = points[n]
        ch = "RGB"[c]
        ref = root / "hero" / n / "reference-2048.png"
        imgs = [base / "edition" / n / "035.png", base / "../vol6" / tag / n / "035.png", ref]
        ly = 172 + 420 * j
        for k, path in enumerate([ref, *imgs]):
            if not k:
                left, top = x - 206, y - 154
                pic = Image.open(path).convert("RGB").crop((left, top, left + 428, top + 320))
                d = ImageDraw.Draw(pic)
                d.rectangle((203, 151, 220, 168), outline="#ffdd72", width=2)
                d.line(((222, 150), (268, 104), (325, 104)), fill="#ffdd72", width=2)
                d.text((272, 72), ch, font=font(22, True), fill="#ffdd72")
            else:
                pic = crops(path, (x - 101, y - 74, ""), 214, 160)
            sheet.paste(pic, (32 + 444 * k, ly))
        label(32, ly + 338, f"{txt}   ·   x {x}   y {y}", 20)
        for k, label_id in enumerate(("R5", tag)):
            (data,) = [
                r
                for r in readings
                if r["scene"] == n and r["version"] == label_id and r["width"] == "12" and r["channel"] == ch
            ]
            val = float(data["native"])
            label(
                32 + 444 * (k + 1),
                ly + 338,
                f'{ch}    {val:.6f}     {float(data["bias_pct"]):+.2f}%',
                20,
                "#ffdb97" if abs(float(data["bias_pct"])) > 5 else "#d4ecd9",
            )
        label(1364, ly + 338, f'{ch}    {float(data["cycles"]):.6f}', 20)
    sheet.save(out / "location.png", compress_level=3)


if __name__ == "__main__":
    make(Path(sys.argv[1]), sys.argv[2])
