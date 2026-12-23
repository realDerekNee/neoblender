"""A compact cost breakdown with all missed seeds retained. Offline only."""

import json
import sys
from statistics import median

from PIL import Image, ImageDraw, ImageFont
from product_score import require_historical, root, rows_of, subjects
from score import csvout

titles = {
    32: "起点  ·  96 spp 再判断",
    33: "起点换种子",
    34: "暗部 2 spp",
    35: "不透明背景 8 spp",
    36: "玻璃只预滤反照率",
    37: "快速颜色降噪",
    38: "暗部 4、亮部 8 spp",
    39: "矩形灯专用计算",
    40: "稳定透射区早停",
    41: "暗部 2 spp 加后滤",
    42: "稳定透射区换种子",
    43: "暗部后滤换种子",
    44: "暗部后滤",
    45: "按受光方向选灯",
    46: "亮玻璃提前判断",
    47: "玻璃外暗边 2 spp",
    48: "不透明中段 48 spp",
    49: "新种子与两组新基线",
    50: "四维采样表向量化",
}
stages = [int(v) for v in sys.argv[2:]] or [32, 34, 35, 36]
assert stages == sorted(set(stages))
dest = root / f"round{stages[-1]}"
table = []
for i in stages:
    require_historical(f"round{i}")
    folder = root / f"round{i}"
    seeds = json.loads((folder / "recipe.json").read_text())["seeds"]
    costs = list(rows_of(folder / "allocation.csv"))
    warm = list(rows_of(folder / "shared.csv"))
    summary = list(rows_of(folder / "budget.csv"))
    assert [b["scene"] for b in summary] == list(subjects)
    for b in summary:
        scene = b["scene"]
        trials = [v for v in warm if v["scene"] == scene]
        vals = [v for v in costs if v["scene"] == scene]
        assert sorted(int(r["seed"]) for r in trials) == sorted(seeds)
        assert len(vals) == len(trials) == len(seeds) == 3
        if i == 32:
            lookup = list(rows_of(root / "round32/rounds22-32.csv"))
            update = next(v for v in lookup if v["scene"] == scene and v["round"] == "32")
            for key in ("passed", "vs_classic", "vs_cycles", "classic_passed", "legacy_passed"):
                b[key] = update[key]
            cyc = next(v for v in rows_of(root / "round26/controls.csv") if v["scene"] == scene and v["engine"] == "cycles")
            for name, metric in [("psnr", "psnr"), ("ssim", "ssim"), ("detail", "edge_db")]:
                b["min_" + name + "_margin"] = round(min(float(r[metric]) for r in trials) - float(cyc[metric]), 7)
        assert bool(b["vs_cycles"]) == (int(b["passed"]) == 3)
        assert bool(b["vs_classic"]) == (int(b["passed"]) == int(b["classic_passed"]) == 3)
        table.append({
            "round": i, "scene": scene, "label": titles[i], "control_round": 49 if i >= 49 else 26,
            "seeds": " ".join(map(str, seeds)), "median_spp": median(float(v["avg_spp"]) for v in vals),
            "median_paths": median(int(v["paths"]) for v in vals), **b,
        })

# Scales are fixed per column. Targets use the measured controls of each row.
def render(dest, rows):
    width = 1824
    height = 326 + len(stages) * 66
    canvas = Image.new("RGB", (width, height), "#0d171f")
    paint = ImageDraw.Draw(canvas)
    main, quiet, blue, green, orange = "#eef6fc", "#afc3d0", "#77b8fc", "#62e6c0", "#ffbf74"

    def label(x, y, content, size=22, color=main, bold=False, anchor="lm", limit=None):
        font = ImageFont.truetype("/System/Library/Fonts/Hiragino Sans GB.ttc", size, index=int(bold))
        if limit is not None:
            assert paint.textlength(content, font=font) < limit, content
        paint.text((x, y), content, fill=color, font=font, anchor=anchor)

    label(42, 57, "单帧成本拆分", 47, main, True)
    label(42, 118, "M4 Pro   /   1280 × 720   /   Metal   /   三种子热渲染中位数，单位为毫秒", 23, quiet)
    for j, (name, color) in enumerate([("追踪", blue), ("降噪", green), ("其余", quiet), ("10 倍目标", orange)]):
        x = 1052 + j * 177
        paint.rounded_rectangle((x, 47, x + 26, 65), 3, fill=color)
        label(x + 39, 56, name, 22, main)
    label(1780, 119, "未过线时显示达标数，保留耗时供分析", 22, orange, anchor="rm")
    label(43, 190, "轮次", 20, quiet)
    label(127, 190, "本轮实验", 20, quiet)
    scales = []
    for j, title in enumerate(["手机", "香水", "音箱"]):
        x = 414 + 465 * j
        scale = max(float(v["median_total_ms"]) for v in rows[j::3])
        scale = (int(scale / 20) + 1) * 20
        scales.append(scale)
        label(x, 188, title, 29, main, True)
        label(x + 416, 190, f"0 – {scale} ms", 20, quiet, anchor="rm")
    for k, i in enumerate(stages):
        y = 248 + k * 66
        if k % 2 == 0:
            paint.rounded_rectangle((26, y - 31, width - 26, y + 31), 9, fill="#172733")
        label(44, y, str(i), 25, quiet, True)
        label(127, y, titles[i], 21, main, limit=280)
        for j, b in enumerate(rows[k * 3 : k * 3 + 3]):
            x = 414 + j * 465
            rate = 254 / scales[j]
            total, trace, den = [float(b["median_" + v + "_ms"]) for v in ("total", "trace", "denoise")]
            target = x + round(rate * float(b["both_10x_ms"]))
            passed = int(b["passed"]) == 3
            trace_end, den_end, end = [x + round(rate * v) for v in (trace, min(total, trace + den), total)]
            for a, z, color in [(x, trace_end, blue), (trace_end, den_end, green), (den_end, end, quiet)]:
                if z > a:
                    paint.rectangle((a, y - 10, z - 1, y + 10), fill=color)
            paint.line((target, y - 18, target, y + 18), fill=orange, width=3)
            label(x + 346, y, f"{total:.1f}", 23, main if passed else orange, True, "rm")
            label(x + 416, y, b["passed"] + "/3", 20, quiet if passed else orange, False, "rm")
    label(42, height - 69, "每列独立刻度。黄色线为原路径和 Cycles 中较快一方的十分之一。整帧、追踪与降噪分别取中位数，剩余时长以灰色表示。", 21, quiet)
    label(42, height - 31, "对各自 8192 spp 参考图，整幅 PSNR、SSIM 与最细 10% 区域 PSNR 都须追平实际计时 Cycles 档。任一种子未达标即不计加速比。", 21, quiet)
    canvas.save(dest)


csvout(dest / "stages.csv", table)
render(dest / "stages.png", table)
