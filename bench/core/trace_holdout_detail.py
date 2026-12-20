"""Display held seeds and prices with identical transforms, including failures."""

import sys
from pathlib import Path

import product_metal as pm
from physics_r2_report import FG, GOLD, MINT, SOFT, canvas, read
from trace_agx_check import build
from trace_agx_sheet import convert
from trace_detail_gate import SCENE, WINDOW, image, refs
from trace_strata_figures import tile


def overview(root):
    # Two independent fixtures. The first test separates radiance sampling
    # from postprocessing with a bit-identical input check.
    from trace_scene_summary import evaluate

    ns = (153, 155)
    scores, _ = evaluate(root, ns)
    exe = build(True)
    page, _, text = canvas(1664, 1384)
    text(34, 44, "玻璃留出种子    /    瓶底与右侧倒影", 32, FG, True)
    text(
        34,
        91,
        "瓶底用统一曝光 ×6 放大四倍。下方倒影为相同显示变换下的原尺寸裁切。每个数字都来自该列独立整帧。",
        20,
        SOFT,
    )
    truth = refs(root).mean(0)
    tmp = pm.work / "held153.rgba"
    for y, n, labels in [
        (
            133,
            153,
            [
                ("base", "未分层对照"),
                ("sample", "仅采样"),
                ("nested", "采样＋重建"),
                ("pair", "成对分层"),
                ("soft", "较弱增强"),
            ],
        ),
        (
            755,
            155,
            [("base", "未分层对照"), ("cells", "GGX 邻点表"), ("split", "原概率分层")],
        ),
    ]:
        rows = {
            q["mode"]: q
            for q in read(root / f"round{n}/cases.csv")
            if q["scene"] == SCENE
        }
        if n == 153:
            assert (
                rows["sample"]["raw"] and rows["sample"]["raw"] == rows["nested"]["raw"]
            )
        page.paste(tile(truth), (32, y + 38))
        text(32, y + 14, "8192 × 3 均值", 21, SOFT, True)
        text(32, y + 368, f"种子 {rows['base']['seed']}", 21, FG, True)
        for j, s in enumerate(
            ["4 × 4 分块误差", "断点行 / 行变异系数", "整帧中位时间"]
        ):
            text(32, y + 483 + 36 * j, s, 19, SOFT)
        for i, (k, label) in enumerate(labels):
            x = 302 + 270 * i
            r = rows[k]
            q = next(
                z
                for z in scores
                if z["round"] == n and z["scene"] == SCENE and z["mode"] == k
            )
            p = Path(r["path"])
            assert pm.digest(p) == r["sha"]
            page.paste(tile(image(p)[WINDOW]), (x, y + 38))
            rgb = convert(exe, p, tmp, r["seed"])[0].convert("RGB")
            page.paste(rgb.crop((647, 584, 883, 720)), (x, y + 318))
            c = MINT if q["local"] and q["passed"] == q["count"] else GOLD
            text(x, y + 14, label, 20, c, True)
            text(x, y + 483, f"{q['block']:.2f}%", 22, c, True)
            text(x, y + 519, f"{q['gaps']}  /  {q['cv']:.3f}", 20, FG)
            text(x, y + 555, f"{float(r['ms']):.1f} ms", 20, FG)
        if n == 155:
            for j, (label, color) in enumerate(
                [
                    ("本次局部和整图均过", MINT),
                    ("至少有一项没过", GOLD),
                    ("上排中间两列使用", SOFT),
                    ("同一份原始光路", SOFT),
                ]
            ):
                text(1180, y + 95 + 48 * j, label, 21, color, True)
    page.save(root / "round153/held.png")


if __name__ == "__main__":
    overview(Path(sys.argv[1]).resolve())
