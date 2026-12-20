"""Every paired, ordered five-way comparison, including the original binaries."""

import sys
from pathlib import Path
from statistics import mean, median

from paired_pacing import save
from physics_r2_report import FG, GOLD, MINT, SOFT, canvas, read
from trace_glass_ab import score
from trace_strict_controls import MODES


def main(root):
    d = root / "round151"
    score(d, 3)
    arms = read(d / "paired.csv")
    stats = []
    for key in MODES:
        a = [r for r in arms if r["version"] == key]
        ref = [r for r in arms if r["version"] == "R7"]
        assert (
            len(a) == 3
            and len(ref) == 3
            and all(
                x["hash"] == y["hash"] and x["step"] == y["step"]
                for x, y in zip(a, ref, strict=True)
            )
        )
        z = [float(r["ms"]) for r in a]
        dif = [t - float(r["ms"]) for t, r in zip(z, ref, strict=True)]
        stats.append(
            {
                "variant": key,
                "mean": mean(z),
                "median": median(z),
                "relative": mean(dif),
                "count_slower": sum(t > 0 for t in dif),
                "min_diff": min(dif),
                "max_diff": max(dif),
                **{
                    f: mean(float(r[f]) for r in a)
                    for f in (
                        "gpu",
                        "trace",
                        "den",
                        "idle",
                        "encode",
                        "commit",
                        "wait_less_gpu",
                    )
                },
            }
        )
    save(d / "five.csv", stats)
    img, draw, text = canvas(1480, 770)
    text(36, 41, "香水 R7 / R8    ·    同一轮排队的 15 次完整配对请求", 33, FG, True)
    text(
        36,
        93,
        "每点取三帧热计时的中位。每组使用同一种子和采样预算，各组轮换执行顺序。",
        22,
        SOFT,
    )
    a = [float(v["ms"]) for v in arms]
    lo = int(min(a) // 100 * 100)
    hi = int((max(a) // 100 + 1) * 100)
    left, right = 310, 1220
    coord = lambda x: left + (x - lo) / (hi - lo) * (right - left)
    for k in range(lo, hi + 1, 100):
        x = coord(k)
        draw.line([x, 161, x, 664], fill="#263944")
        text(x, 139, str(k), 18, SOFT, False, "mm")
    text(1420, 139, "均值，ms", 18, SOFT, False, "rm")
    for i, title in enumerate(
        ["R7 原版", "R8 原版", "裁掉两段", "只编入重排", "只编入剔除"]
    ):
        key = MODES[i]
        color = GOLD if i < 2 else MINT
        y = 208 + 98 * i
        v = [float(r["ms"]) for r in arms if r["version"] == key]
        text(36, y, title, 24, FG, True)
        draw.line([coord(min(v)), y, coord(max(v)), y], fill=color, width=2)
        for j, t in enumerate(v):
            x = coord(t)
            offset = (j - 1) * 10
            draw.ellipse((x - 5, y - 5 + offset, x + 5, y + 5 + offset), fill=color)
        text(1420, y, f"{mean(v):.2f}", 27, color, True, "rm")
    text(
        36,
        710,
        "编入的实验都未打开运行开关。逐像素校验原始二进制与消融的成片。",
        21,
        SOFT,
    )
    img.save(d / "paired.png")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
