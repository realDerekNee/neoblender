"""Show measured packing in film coordinates, including protected single-pixel lights."""

import re
import sys
from pathlib import Path

import numpy as np
from paired_pacing import save
from physics_r2_report import FG, GOLD, MINT, SOFT, canvas, read
from PIL import Image
from trace_tangent_cpu import get


def geometry(folder):
    log = (folder / "gpu.log").read_text()
    layouts = re.findall(r"nb: oidn region (.+) network (\d+)x720", log)
    assert len(layouts) == 4 and len(set(layouts)) == 1
    shape, width = layouts[0]
    gaps = []
    for d in re.finditer(r"Gap \{ start: (\d+), boxes: (\d+), stride: (\d+) \}", shape):
        left, n, s = map(int, d.groups())
        gaps.append((left, left + n * s, n))
    if not gaps:
        band = re.search(
            r"Band \{ width: 1280, left: (\d+), right: (\d+), step: (\d+) \}", shape
        )
        l, r, s = map(int, band.groups())
        gaps = [(0, l, l // s), (1280 - r, 1280, r // s)]
    assert 1280 - sum(b - a - boxes for a, b, boxes in gaps) == int(width)
    return gaps, int(width)


def diagram(root):
    d = root / "round114"
    panel, draw, txt = canvas(1520, 1210)
    txt(36, 50, "只压缩亮点和主体之间的平坦暗区", 36, FG, True)
    txt(1486, 50, "种子 13147    /    全幅 1280 × 720", 24, SOFT, anchor="rm")
    idx = 13147
    photos = d / "phone_dark"
    final = photos / f"ref80e085_{idx}"
    (p,) = final.glob("*spp.png")
    left, top = 114, 106
    with Image.open(p) as frame:
        panel.paste(frame.convert("RGB"), (left, top))
    z = get(idx, 64, 0.095)
    checks = []
    diagnostic = []
    for x, y in [(176, 648), (848, 696)]:
        c = z["guide"][0][y : y + 8, x : x + 8]
        r, t = np.unravel_index(c.max(-1).argmax(), (8, 8))
        u = x + t
        v = y + r
        diagnostic.append((u, v))
        checks.append(
            {
                "tile_x": x,
                "tile_y": y,
                "x": u,
                "y": v,
                "samples": z["counts"][v, u],
                "peak": float(c.max()),
                "mean_peak": float(c.mean((0, 1)).max()),
            }
        )
        a, b = left + int(u), top + int(v)
        draw.ellipse((a - 14, b - 14, a + 14, b + 14), width=2, outline=GOLD)
        draw.line((a, b - 14, a, b - 65, a + 27, b - 65), width=2, fill=GOLD)
        txt(a + 35, b - 65, f"({u}, {v})", 21, GOLD)
    txt(
        115,
        862,
        "圆圈为 CPU 原始光路中触发保护的两个小块的峰值位置。底图是本轮 Metal 成片。",
        22,
        SOFT,
    )
    spans = []
    for j, (k, label) in enumerate(
        [
            ("ref64e095", "连续保留"),
            ("ref64split", "分段保留"),
            ("ref80e085", "主选方案"),
        ]
    ):
        g, w = geometry(photos / f"{k}_{idx}")
        (row,) = [
            r for r in read(d / "seed.csv") if r["mode"] == k and int(r["seed"]) == idx
        ]
        assert int(row["width"]) == w
        for a, b, count in g:
            spans.append({"mode": k, "width": w, "first": a, "stop": b, "boxes": count})
            assert not any(a <= x < b for x, _ in diagnostic)
        y = 945 + 84 * j
        txt(115, y - 26, f"{label}      {k}", 22, FG, True)
        txt(
            1395,
            y - 26,
            f"网络宽 {w} px      降噪 {float(row['denoise_ms']):.2f} ms      整帧 {float(row['ms']):.2f} ms",
            22,
            SOFT,
            anchor="rm",
        )
        draw.rectangle((left, y, left + 1279, y + 24), fill=MINT)
        for a, b, count in g:
            draw.rectangle((left + a, y, left + b - 1, y + 24), fill="#3a526a")
        for a, _ in diagnostic:
            draw.rectangle(
                (left + int(a) - 2, y - 2, left + int(a) + 2, y + 26), fill=GOLD
            )
    txt(
        115,
        1173,
        "绿色保留原分辨率，蓝灰色压缩平坦暗区，金色标出两个亮点所在的列。时间取整帧中位对应的热帧。",
        22,
        SOFT,
    )
    save(d / "intervals.csv", spans)
    save(d / "points.csv", checks)
    panel.save(d / "map.png")


if __name__ == "__main__":
    diagram(Path(sys.argv[1]))
