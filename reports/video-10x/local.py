"""Find where the new renderer loses most against d4. Fixed, non-overlapping 48px cells."""
from pathlib import Path
import csv
import numpy as np
from PIL import Image, ImageDraw
from bench import N, H, W, decode, mp4, truth, luma
from compare import WHITE, GOLD, TEAL, GREY, BG, label

OUT = Path(__file__).parent
SIDE = 48
cols = (24, 432, 840)


def tile_mae(error):
    return np.abs(error).reshape(H//SIDE, SIDE, W//SIDE, SIDE).mean(axis=(1, 3), dtype=np.float64)


def audit(s, key, city, writer):
    seq = [decode(mp4(s, k)) for k in ("d4", key)] + [truth(s)]
    worst = {}
    prior = None
    for i in range(N):
        a, b, ref = [luma(x[i].astype("f")) for x in seq]
        e = np.stack([a-ref, b-ref])
        for metric in ("spatial", "temporal"):
            if metric == "temporal" and i == 0:
                continue
            old, new = map(tile_mae, e if metric == "spatial" else e-prior)
            diff = new-old
            y, x = np.unravel_index(diff.argmax(), diff.shape)
            point = (diff[y,x], i, x*SIDE, y*SIDE, old[y,x], new[y,x])
            writer.writerow([s, metric, *point])
            if metric not in worst or point > worst[metric]:
                worst[metric] = point
        prior = e
    view = Image.new("RGB", (1248, 1040), BG)
    draw = ImageDraw.Draw(view)
    label(draw, (24, 36), city+"    /    局部误差增幅最大的 48 × 48 像素", 25, bold=True)
    label(draw, (1224, 36), "8×", 22, GREY, right=True, mono=True)
    for n, (m, text) in enumerate([("spatial", "亮度误差"), ("temporal", "相邻帧残差变化")]):
        change, i, x, y, old, new = worst[m]
        top = 90 + 475*n
        print(s, m, i, x, y, old, new, change)
        label(draw, (24, top), f"{text}    /    第 {i} 帧    ·    左上角 ({x}, {y})    ·    平均绝对误差增加 {change:.2f} 灰阶", 20)
        for j, (src, title, color) in enumerate(zip(seq, [f"原版    {old:.2f}", f"新方法    {new:.2f}", "参考    256 spp"], [GOLD,TEAL,WHITE])):
            label(draw, (cols[j], top+36), title, 19, color)
            crop = Image.fromarray(src[i, y:y+SIDE, x:x+SIDE])
            view.paste(crop.resize((384, 384), Image.Resampling.NEAREST), (cols[j], top+58))
    view.save(OUT / f"{s}-detail.png")


with (OUT / "local.csv").open("w") as file:
    writer = csv.writer(file, lineterminator="\n")
    writer.writerow(["scene", "metric", "max_increase", "frame", "x", "y", "baseline", "prototype"])
    audit("interior", "k3-10-1.3", "日光客厅", writer)
    audit("perfume", "k1-12-1.0", "玻璃香水瓶", writer)
