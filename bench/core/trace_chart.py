"""Compare only normal dispatch in timing bars, never split-pass totals."""

import csv
import sys
from pathlib import Path

from physics_r2_report import FG, GOLD, MINT, PANEL, SOFT, canvas
from trace_breakdown import SAFE
from trace_panels import TITLES, counters, png, tile

LABELS = {
    "old": "原路径",
    "plain": "新内核",
    "static": "静态加速结构",
    "means": "材质预计算",
    "fixed": "再加固定槽位",
    "rect": "再加面光源专用计算",
    "defer": "面光源档 + 提前终止",
    "transmit": "面光源档 + 透射简化",
    "both": "提前终止 + 透射简化",
    "hits": "按命中和未命中分组",
    "glass": "按透射材质分组",
    "combined": "终止 + 透射 + 命中分组",
}


def chart(root):
    d = root / "round67"
    counters(d)
    with (d / "speed.csv").open() as f:
        rows = list(csv.DictReader(f))
    board, draw, text = canvas(1984, 1310)
    text(40, 50, "追踪耗时逐项对比", 43, FG, True)
    text(
        1932, 51, "512 × 288    /    固定 16 spp    /    无降噪", 24, SOFT, False, "rm"
    )
    for i, key in enumerate(SAFE):
        x = 40 + 968 * i
        data = [q for q in rows if q["scene"] == key]
        base = next(q for q in data if q["mode"] == "plain")
        peak = max(float(q["trace_ms"]) for q in data)
        normal = float(base["trace_ms"])
        limit = min(float(q["trace_ms"]) for q in data)
        draw.rounded_rectangle((x, 110, x + 936, 1207), 16, PANEL)
        text(x + 26, 155, TITLES[key], 32, FG, True)
        for j, (label, mode) in enumerate(
            [("新内核基线", "plain"), ("固定槽位", "fixed"), ("按命中分组", "hits")]
        ):
            left = x + 23 + 300 * j
            tile(board, png(d, key, "233_" + mode), left, 202, 288)
            text(left, 397, label, 21, SOFT)
        text(x + 24, 456, "配置", 22, SOFT)
        text(x + 318, 456, "GPU 内核    +    其余追踪开销", 21, SOFT)
        text(x + 903, 456, "合计 ms", 22, SOFT, False, "rm")
        for j, (mode, label) in enumerate(LABELS.items()):
            y = 514 + j * 58
            hit = next((q for q in data if q["mode"] == mode), None)
            text(x + 23, y, label, 20)
            if not hit:
                text(x + 902, y, "无透射", 20, SOFT, False, "rm")
                continue
            time = float(hit["trace_ms"])
            gpu = float(hit["gpu_ms"])
            bar = 495 / peak
            start = x + 287
            tint = MINT if time < normal else "#92b5ec"
            draw.rectangle((start, y - 13, start + time * bar, y + 13), fill="#566a80")
            draw.rectangle((start, y - 13, start + gpu * bar, y + 13), fill=tint)
            text(start + 10, y, f"{gpu:.1f}", 17, "#0b2030", True)
            text(
                x + 902, y, f"{time:.2f}", 22, GOLD if time == limit else FG, True, "rm"
            )
        draw.line(
            (x + 287 + normal * 495 / peak, 491, x + 287 + normal * 495 / peak, 1174),
            fill=GOLD,
            width=2,
        )
    text(
        40,
        1254,
        "手机面光源档改变采样分布，香水透射简化改变像素。竖线为内核基线，数值为两种子热运行中位数的平均。",
        23,
        SOFT,
    )
    board.save(d / "compare.png")


if __name__ == "__main__":
    chart(Path(sys.argv[1]))
