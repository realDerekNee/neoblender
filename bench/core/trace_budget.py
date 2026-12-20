"""One-page cost breakdown from committed round 70 timings. Offline only."""

import sys
from pathlib import Path

from physics_r2_report import FG, GOLD, MINT, PANEL, SOFT, canvas
from trace_review import PRODUCTS, read

KEYS = (
    ("gpu_ms", "GPU 追踪", MINT),
    ("pause_request_ms", "主动间隔", "#9DBAFF"),
    ("other_trace_ms", "追踪其余开销", "#7886B0"),
    ("denoiser_ms", "降噪", "#F4B16A"),
    ("other_ms", "读回等", "#C4AFDF"),
)
NAMES = ("Cycles 整帧", "原路径波前", "优化追踪", "再加分区和停采")


def plot(root, path):
    d = root / "round70"
    times = {(x["scene"], x["mode"]): x for x in read(d / "speed.csv")}
    frames = {(x["scene"], x["mode"]): x for x in read(d / "budget.csv")}
    board, draw, text = canvas(1940, 1152)
    text(46, 55, "距离 10 倍，每帧还差多少时间", 39, FG, True)
    text(
        1890,
        53,
        "物理档   /   720p   /   128 spp 上限   /   自适应 0.05",
        22,
        SOFT,
        False,
        "rm",
    )
    for x, (_, name, color) in zip((337, 579, 810, 1102, 1298), KEYS, strict=True):
        draw.rounded_rectangle((x, 108, x + 20, 128), 3, color)
        text(x + 32, 119, name, 21, SOFT)
    text(1883, 118, "整帧毫秒", 21, SOFT, False, "rm")
    scale = 0.951
    start = 340
    for j, sc in enumerate(PRODUCTS):
        y = 161 + 433 * j
        draw.rounded_rectangle((34, y, 1906, y + 414), 15, PANEL)
        ref = float(times[sc, "old"]["cycles_ms"])
        line = start + scale * ref / 10
        text(64, y + 46, "手机" if not j else "香水", 28, MINT, True)
        text(line, y + 47, f"10 倍预算   {ref / 10:.1f} ms", 22, GOLD, True, "mm")
        r = times[sc, "base"]
        bias, third = float(r["bias_pct"]), float(r["third_pct"])
        text(
            1867,
            y + 46,
            f"优化追踪    /    平均能量偏差 {bias:+.2f}%    ·    独立种子线性误差 {third:.2f}%    ·    未通过",
            22,
            GOLD,
            False,
            "rm",
        )
        for k, mode in enumerate((None, "old", "base", "fast")):
            v = y + 113 + 76 * k
            text(66, v, NAMES[k], 24)
            if mode is None:
                ms = ref
                draw.rectangle(
                    (start, v - 19, start + scale * ms, v + 19), fill="#738191"
                )
            else:
                sample = frames[sc, mode]
                ms = float(sample["total_ms"])
                assert abs(ms - float(times[sc, mode]["ms"])) < 1e-6
                assert times[sc, mode]["qualified"] == "False"
                x = start
                for key, _, c in KEYS:
                    length = float(sample[key]) * scale
                    draw.rectangle((x, v - 19, x + length, v + 19), fill=c)
                    if length > 48:
                        center = x + length / 2
                        if abs(center - line) < 24:
                            center = min(x + length - 16, line + 27)
                        text(
                            center,
                            v,
                            f"{float(sample[key]):.0f}",
                            18,
                            "#0C1720",
                            True,
                            "mm",
                        )
                    x += length
                assert abs(x - start - scale * ms) < 1e-5
            text(1867, v, f"{ms:.1f}", 24, FG, True, "rm")
        for dy in range(74, 382, 13):
            draw.line((line, y + dy, line, y + dy + 7), fill=GOLD, width=3)
    text(
        47,
        1065,
        "Neo 取每档整帧中位数对应的实际帧。主动间隔按请求时长计，其余追踪包含提交和等待。Cycles 只列整帧。",
        22,
        SOFT,
    )
    text(
        47,
        1111,
        "第 70 轮同设置实测。两景的原路径、优化追踪和进一步停采均未过完整物理门槛，不能以耗时比宣称同画质提速。",
        22,
        GOLD,
    )
    board.save(path)


if __name__ == "__main__":
    plot(Path(sys.argv[1]), Path(sys.argv[2]))
