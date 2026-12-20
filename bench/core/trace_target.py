"""Show the confirmation cost against a same-run 10x target, without re-pricing work."""

import sys
from pathlib import Path

from physics_r2_report import FG, GOLD, MINT, SOFT, canvas, read
from trace_breakdown import SAFE
from trace_panels import TITLES


def panel(records, chosen, dest):
    board, dr, txt = canvas(1760, 1104)
    txt(40, 55, "离 10 倍还差多少时间", 39, FG, True)
    txt(
        1710,
        55,
        "实测热帧   ·   毫秒   ·   竖线为同批 Cycles 用时的十分之一",
        23,
        GOLD,
        False,
        "rm",
    )
    keys = (
        "gpu_timestamp_ms",
        "requested_sleep_ms",
        "trace_remainder_ms",
        "denoise_ms",
        "other_ms",
    )
    colors = ("#69b7f5", "#70deba", "#bdadff", "#ffb393", "#e4ce83")
    for i, (color, label) in enumerate(
        zip(
            colors,
            ("Metal 命令", "主动让出请求", "追踪其余时间", "降噪与重建", "其他"),
            strict=True,
        )
    ):
        x = 40 + i * 310
        dr.rounded_rectangle((x, 111, x + 21, 132), radius=5, fill=color)
        txt(x + 38, 121, label, 23, FG, True)
    for i, sc in enumerate(SAFE):
        y = 201 + i * 393
        mains = sorted(
            [r for r in chosen if r["scene"] == sc and r["role"] == "primary"],
            key=lambda r: int(r["glossy"]),
        )
        assert len(mains) == 2
        rows = [
            next(p for p in records if p["scene"] == sc and p["mode"] == m["mode"])
            for m in mains
        ]
        target = float(rows[0]["budget_ms"])
        assert target == float(rows[1]["budget_ms"])
        ceiling = max(target, *[float(x["hot_ms"]) for x in rows])
        factor = 1000 / ceiling
        txt(40, y, f"{TITLES[sc]}    /    目标 {target:.2f} ms", 28, FG, True)
        txt(1710, y, f"本行长度上限   {ceiling:.2f} ms", 21, SOFT, False, "rm")
        for j, r in enumerate(rows):
            z = y + 77 + 149 * j
            total = float(r["hot_ms"])
            txt(40, z, "产品 8" if j == 0 else "同深度 12", 25, FG, True)
            txt(40, z + 47, r["mode"], 21, SOFT)
            left = 270
            for key, c in zip(keys, colors, strict=True):
                right = left + factor * float(r[key])
                dr.rectangle((left, z - 18, right, z + 18), fill=c)
                left = right
            assert abs(left - 270 - total * factor) < 1e-4
            x = 270 + factor * target
            dr.line((x, z - 32, x, z + 32), fill=GOLD, width=6)
            for k, (key, c) in enumerate(zip(keys, colors, strict=True)):
                txt(270 + k * 192, z + 60, f"{float(r[key]):.2f}", 22, c, True)
            txt(1325, z, f"{total:.2f} ms", 28, FG, True)
            label = f"{float(r['speed']):.2f}×" if r["speed"] else "未过线"
            txt(1710, z, label, 27, MINT if r["speed"] else GOLD, True, "rm")
            gap = total - target
            txt(
                1325,
                z + 60,
                f"仍需节省 {gap:.2f} ms" if gap > 0 else "时间满足预算",
                23,
                SOFT,
            )
        dr.line((40, y + 349, 1710, y + 349), fill="#334457")
    txt(
        40,
        999,
        "各场景单独标尺。每行五个数字按色块顺序，均取同一张中位整帧。主动让出按次数乘 3 ms 计。",
        23,
        SOFT,
    )
    txt(
        40,
        1053,
        "追踪其余时间含命令编码、额外等待和读回。所有时间都计入总耗时，单独统计的降噪中位数见表格。",
        23,
        SOFT,
    )
    board.save(dest / "target.png")


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    panel(
        read(root / "round90/pacing.csv"),
        read(root / "round90/selection.csv"),
        root / "round94",
    )
