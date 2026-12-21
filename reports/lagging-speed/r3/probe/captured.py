"""Recompute the time of each actual scored file and the effect of using that frame alone."""
from pathlib import Path
from statistics import geometric_mean, median
import csv
import itertools
import json
import sys

base = Path(sys.argv[1])
labels = dict(h="手机", c="Classroom", s="音箱", w="水景", p="香水小图")
output = [
    "# 只计最终出图帧的对照",
    "",
    "计时进程保留最后一张热帧线性图。下表只用生成该图的那一次墙钟，Cycles 也作同样处理。"
    "同时列出使用全部热帧的原定统计，保留两者方向不一致的结果。"
    "每行固定同票，同种子比较各版。两版时间分别取中位数，百分比在同种子相同位置配对后计算。"
    "水景的计时范围见[方法](METHOD.md)，香水限于 640 × 360 诊断。",
    "",
    "| 场景 | 票 | 左 → 右 | 左末帧 ms | 右末帧 ms | Cycles 末帧 ms | 配对变化 | 正序 | 反序 | 胜 | 全热帧变化 |",
    "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
]
with (base / "frames.csv").open() as f:
    rows = list(csv.DictReader(f))
with (base / "pairs.csv").open() as f:
    comparisons = list(csv.DictReader(f))
for key, group in itertools.groupby(rows, lambda r: r["ticket"]):
    group = list(group)
    times = {}
    for row in group:
        t = float(row["last_wall_ms"])
        assert t == json.loads(row["series"])[-1]
        times.setdefault(row["arm"], []).append(t)
    cyc, = times["Cycles"]
    for item in comparisons:
        if item["ticket"] != key:
            continue
        a, b = item["arms"]
        x, y = times[a], times[b]
        assert len(x) == len(y) == int(item["count"])
        n = len(x) // 2
        ratios = [q/p for p,q in zip(x,y)]
        vals = [labels[item["code"]], item["batch"], a + " → " + b]
        vals.extend(f"{v:.2f}" for v in [median(x), median(y), cyc])
        vals.extend(f"{100*(r-1):+.2f}%" for r in [
            median(ratios), geometric_mean(ratios[:n]), geometric_mean(ratios[n:])])
        vals.extend([f"{sum(r<1 for r in ratios)}/{len(ratios)}", f"{float(item['warm_ms_median_pct']):+.2f}%"])
        output.append("| " + " | ".join(vals) + " |")
assert len(output) == len(comparisons) + 6
(base / "CAPTURED.md").write_text("\n".join(output) + "\n")
