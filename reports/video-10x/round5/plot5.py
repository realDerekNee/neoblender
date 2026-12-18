"""Plot quality relative to the archived films at estimated continuous throughput."""

import csv
from PIL import Image, ImageDraw
from score5 import here
from compare import label, BG, GOLD, TEAL, WHITE, GREY

with (here / "summary.csv").open() as f:
    stats = {(r["scene"], r["tag"]): r for r in csv.DictReader(f)}
canvas = Image.new("RGB", (1710, 850), BG)
d = ImageDraw.Draw(canvas)
label(d, (48, 56), "光路分离     /     增加当前帧采样，能换回多少画质？", 36, WHITE, bold=True)
label(d, (1662, 56), "五个机位   ·   1080p   ·   本机 Metal", 23, GREY, right=True)
label(d, (48, 116), "纵轴为相对原版成片的 PSNR 差值（dB）    ·    横轴为连续渲染速度外推（倍）", 24, GREY)
stages = [("high32", "32 × 3"), ("high16", "16 × 5"), ("hold17", "8 × 17"), ("phase4", "4 × 17")]
for j, (scene, title) in enumerate([("classroom", "Classroom"), ("blind", "Race Spaceship")]):
    x0 = 108 + 845 * j
    w = 690
    h = 452
    top = 221
    label(d, (x0, 178), title, 30, WHITE, bold=True)

    def px(x):
        return x0 + w * x / 10.5

    def py(y):
        return top - y * h / 4.52

    d.rectangle((px(5), top, px(10.5), py(-0.3)), fill="#1e5148")
    for v in [0, -1, -2, -3, -4]:
        d.line((x0, py(v), x0 + w, py(v)), fill="#394553", width=1)
        label(d, (x0 - 16, py(v)), str(v), 21, GREY, right=True, mono=True)
    for v in [0, 2, 5, 8, 10]:
        d.line((px(v), top, px(v), top + h), fill=TEAL if v == 5 else "#394553", width=2 if v == 5 else 1)
        label(d, (px(v) - 7, top + h + 24), str(v), 21, TEAL if v == 5 else GREY, mono=True)
    d.line((x0, py(-0.3), x0 + w, py(-0.3)), fill=TEAL, width=2)
    label(d, (x0 + w - 11, top + 14), "≥ 5×    ·    ≥ -0.30 dB", 18, TEAL, right=True)
    baseline = float(stats[scene, "film64"]["psnr"])
    points = []
    for tag, name in stages:
        row = stats[scene, tag]
        x, y = px(float(row["speed"])), py(float(row["psnr"]) - baseline)
        points.append((x, y))
    d.line(points[:3], fill="#858279", width=3)
    for i, ((tag, name), (x, y)) in enumerate(zip(stages, points)):
        color = TEAL if i == 2 else GOLD
        if i == 3:
            d.rectangle((x - 8, y - 8, x + 8, y + 8), fill=color)
        else:
            d.ellipse((x - 9, y - 9, x + 9, y + 9), fill=color, outline=BG, width=2)
        right = i == 3 and not j
        off = -28 if (i in (1, 2) or right) else 32
        if j == 0 and i == 0:
            x -= 92
            off = 42
        if j == 0 and i == 1:
            x -= 28
            off = -46
        label(
            d,
            (x + 16 if not right else x - 12, y + off),
            name,
            23,
            color,
            mono=True,
            right=right,
            bold=True,
        )
d.line((48, 744, 1662, 744), fill="#394553", width=2)
label(
    d,
    (48, 780),
    "标记数字为每时刻 spp × 时刻数。圆点用同一条光路规则，方块为四个子像素独立降噪。",
    22,
    WHITE,
)
label(d, (48, 818), "绿色区域只表示速度和 PSNR 过线。正式验收同时检查 SSIM 和局部误差。", 21, GREY)
canvas.save(here / "tradeoff.png")
