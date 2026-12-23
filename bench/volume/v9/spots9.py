"""Position chart of all 138 maxima in the three fixed windows. No registration."""

from pathlib import Path
from PIL import Image, ImageDraw
from evidence import font
from plates9 import base, old, new, sites, reference, peaks, pair
import sys


def chart(dest, tag, cy):
    sheet = Image.new("RGB", (1880, 838), "#0d1015")
    draw = ImageDraw.Draw(sheet)
    c1, c2, c3, c4 = "#9fe5c5", "#75b8fc", "#ffb571", "#87919e"

    def text(x, y, words, size=19, color="#f2f6f9", bold=False):
        draw.text((x, y), words, font=font(size, bold), fill=color)

    text(40, 27, "香水  /  138 处亮峰的位置匹配", 36, bold=True)
    text(42, 90, "位置按 2048 参考排列，每帧一对一匹配。各列左下角标出命中数与候选峰数。", 21, "#b4bdcd")
    for j, (color, desc) in enumerate(
        [(c1, "原位命中"), (c2, "相差 1 像素"), (c3, "漏掉参考峰"), (c4, "额外峰")]
    ):
        x = 1118 + j * 189
        draw.ellipse((x, 55, x + 12, 67), fill=color if j < 3 else None, outline=color, width=2)
        text(x + 24, 46, desc, 19, color)
    for k, i in enumerate(sites):
        box, ref, _ = reference(i)
        group = 40 + k * 610
        text(group, 149, f"第 {i} 帧    /    参考 {len(ref)} 峰", 24, bold=True)
        options = [
            ("Neo · 第八轮", old("perfume", i)),
            ("Cycles 补采", base / cy / str(i) / "mix.png"),
            ("Neo · 第九轮", new("perfume", i, tag)),
        ]
        for j, (label, p) in enumerate(options):
            x0 = group + j * 192
            text(x0, 202, label, 20, "#d7dfe9")
            draw.rounded_rectangle((x0, 246, x0 + 179, 730), 8, fill="#18202b")
            pred = peaks(p, box)
            matches = pair(ref, pred, 1)
            by_ref = dict(matches)
            used = set(by_ref.values())
            exact = 0
            for a, (y, x) in enumerate(pred):
                if a not in used:
                    u, v = x0 + 11 + float(x) * 3.5, 258 + float(y) * 3.8
                    draw.ellipse((u - 2, v - 2, u + 2, v + 2), outline=c4)
            for a, (y, x) in enumerate(ref):
                u, v = x0 + 11 + float(x) * 3.5, 258 + float(y) * 3.8
                color = c3
                if a in by_ref:
                    same = (pred[by_ref[a]] == ref[a]).all()
                    color = c1 if same else c2
                    exact += int(same)
                draw.ellipse((u - 2.3, v - 2.3, u + 2.3, v + 2.3), fill=color)
            text(x0, 745, f"命中 {len(matches)}    共 {len(pred)} 峰", 18, bold=True)
            text(x0, 781, f"原位 {exact}    漏峰 {len(ref)-len(matches)}", 17, "#b4bdcd")
    sheet.save(dest)


if __name__ == "__main__":
    chart(Path(sys.argv[1]), *sys.argv[2:])
