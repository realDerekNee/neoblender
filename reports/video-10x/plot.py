"""Plot the 480 paired observations from the committed CSV. No renderer required."""
import csv
from collections import defaultdict
from pathlib import Path

OUT = Path(__file__).parent
data = defaultdict(list)
with (OUT / "frames.csv").open() as stream:
    for r in csv.DictReader(stream):
        data[r["scene"], r["key"]].append(r)

gold, teal, dim, white = "#f3c889", "#66e7ce", "#b4c2ce", "#f2f5f9"
svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="710" viewBox="0 0 1280 710">',
       '<title>逐帧对比原版 4 spp 与新方法，参考为独立 256 spp</title>',
       '<rect width="1280" height="710" fill="#11171e"/>',
       '<g font-family="system-ui, sans-serif" style="font-variant-numeric:tabular-nums">']


def label(x, y, text, color=dim, size=16, anchor="start"):
    svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}">{text}</text>')


label(34, 47, "逐帧画质    /    256 spp 独立参考", white, 25)
label(888, 45, "━   原版 4 spp", gold, 19)
label(1080, 45, "━   新方法", teal, 19)
for col, (s, key, title) in enumerate([("interior", "k3-10-1.3", "客厅平移    /    3 × 10 spp"),
                                       ("perfume", "k1-12-1.0", "香水瓶摇摄    /    1 × 12 spp")]):
    x0 = 103 + col * 620
    label(x0, 99, title, white, 22)
    for idx, (metric, desc, precision) in enumerate([("psnr_db", "PSNR  ↑   dB", 1),
                                                     ("ssim_y", "SSIM  ↑", 4),
                                                     ("temporal_mae_y", "相邻帧残差变化  ↓   灰阶", 2)]):
        y0 = 150 + idx * 181
        label(x0, y0-14, desc)
        curves = []
        for k in ("d4", key):
            rows = data[s, k]
            assert [int(r["frame"]) for r in rows] == list(range(240))
            curves.append([(int(r["frame"]), float(r[metric])) for r in rows if r[metric]])
        vals = [v for curve in curves for _, v in curve]
        lo, hi = min(vals), max(vals)
        delta = [(v1-v0) * (-1 if idx == 2 else 1) for (_, v0), (_, v1) in zip(*curves)]
        print(s, metric, "improved", sum(v > 0 for v in delta), "of", len(delta), "min gain", min(delta))
        for frac in [0, .5, 1]:
            y = y0 + 120*frac
            svg.append(f'<path stroke="#36404a" d="M{x0} {y} h520"/>')
            label(x0-10, y+5, f"{hi-(hi-lo)*frac:.{precision}f}", anchor="end")
        for curve, color in zip(curves, (gold, teal)):
            pts = ' '.join(f"{x0+520*i/239:.1f},{y0+120*(hi-v)/(hi-lo):.1f}" for i,v in curve)
            svg.append(f'<polyline points="{pts}" stroke="{color}" stroke-width="1.8" fill="none"/>')
    for i in (0, 60, 120, 180, 239):
        label(x0+520*i/239, 662, str(i), anchor="middle")
    label(x0+260, 693, "帧号", anchor="middle")
(OUT / "quality.svg").write_text("\n".join(svg + ["</g></svg>\n"]))
