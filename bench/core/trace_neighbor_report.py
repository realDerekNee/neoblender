"""Render the two CPU-only screens without making a GPU timing claim."""

import sys
from pathlib import Path
from statistics import mean

from paired_pacing import save
from physics_r2_report import FG, GOLD, MINT, PANEL, SOFT, canvas, read


def report(root, n):
    d = root / f"round{n}"

    def trial(run, first, spp):
        selected = [
            r
            for r in read(root / f"round{run}/cpu.csv")
            if r["scene"] == "phone_dark"
            and r["policy"] == "local"
            and r["threshold"] == "0.09"
            and int(r["first"]) == first
            and int(r["spp"]) == spp
        ]
        assert sorted(int(v["seed"]) for v in selected) == [233, 9941]
        return {
            "round": run,
            "first": first,
            "spp": spp,
            "avg": mean(float(v["avg"]) for v in selected),
            "max_energy": max(abs(float(v["energy"])) for v in selected),
            "max_error": max(float(v["error"]) for v in selected),
            "min_width": min(int(v["width"]) for v in selected),
            "max_width": max(int(v["width"]) for v in selected),
        }

    rows = [trial(89, 4, 80)] + [
        trial(q, k, s) for q in range(91, n + 1) for s in (80, 96) for k in (1, 2)
    ]
    save(d / "cost.csv", rows)
    board, dr, txt = canvas(1380, 232 + len(rows) * 78)
    txt(40, 48, f"第 {n} 轮    /    平坦区域少采样后，降噪成本会增加吗", 36, FG, True)
    txt(1340, 48, "手机   ·   CPU 筛选", 23, MINT, False, "rm")
    for x, label in [
        (40, "策略"),
        (196, "首检与上限"),
        (392, "平均 spp"),
        (729, "最大降噪宽度"),
        (1140, "最差线性误差"),
    ]:
        txt(x, 118, label, 22, SOFT)
    for i, r in enumerate(rows):
        y = 183 + 78 * i
        dr.rounded_rectangle((24, y - 32, 1356, y + 32), 9, fill=PANEL)
        txt(40, y, {89: "常规", 91: "宽松", 92: "严格"}[r["round"]], 23, FG, True)
        txt(196, y, f"{r['first']}   /   {r['spp']}", 23)
        for x, value, den, color, unit in [
            (392, r["avg"], 8, MINT, ""),
            (729, r["max_width"], 900, GOLD, " 列"),
        ]:
            dr.rectangle((x, y - 8, x + 211 * value / den, y + 8), fill=color)
            txt(x + 222, y, (f"{value:.2f}" if not unit else str(value)) + unit, 21)
        txt(1140, y, f"{r['max_error']:.3f}%", 23, FG, True)
    txt(
        40,
        board.height - 34,
        "同一组两颗种子，统一使用 0.09 阈值和局部联合预滤。网络宽度仅表示计算规模，未换算成延迟。",
        21,
        SOFT,
    )
    board.save(d / "compare.png")


if __name__ == "__main__":
    for n in [91, 92]:
        report(Path(sys.argv[1]).resolve(), n)
