"""A single sheet for the prespecified confirmation. No re-ranking with holdout scores."""

import json
import sys
from pathlib import Path

import numpy as np
from paired_pacing import save
from physics_r2_report import FG, GOLD, MINT, SOFT, canvas, read
from product_linear import image, load, tile
from trace_breakdown import SAFE
from trace_panels import TITLES


def report(root):
    d = root / "round90"
    out = root / "round94"
    out.mkdir(parents=True, exist_ok=True)
    menu = read(d / "selection.csv")
    scores = read(d / "speed.csv")
    seeds = read(d / "seed.csv")
    batch = load(d / "batch.json")
    profiles = []
    poster, dr, txt = canvas(2072, 1284)
    txt(38, 54, "R6    /    用三颗新种子复验预先选定的方案", 40, FG, True)
    txt(
        2032,
        54,
        "Mac mini   ·   Metal   ·   1280 × 720   ·   热帧中位数",
        24,
        MINT,
        False,
        "rm",
    )
    txt(
        40,
        110,
        "每个场景先定参数，再换种子复测。显示种子 4051，误差取 1013、2027、4051 三张中最差的一张。",
        23,
        SOFT,
    )
    results = []
    for i, sc in enumerate(SAFE):
        y = 177 + 522 * i
        choices = [r for r in menu if r["scene"] == sc and r["role"] == "primary"]
        assert sorted(int(q["glossy"]) for q in choices) == [8, 12]

        def select(choice, sc=sc):
            (r,) = [
                q for q in scores if q["scene"] == sc and q["mode"] == choice["mode"]
            ]
            assert r["qualified"] == str(bool(r["speed"]))
            return r

        cyms = float(select(choices[0])["cy_ms"])
        txt(40, y, f"{TITLES[sc]}   /   Cycles   ·   光泽 12", 26, FG, True)
        cy = image(d / "cycles" / f"{sc}_4051.f32", 1280, 720)
        poster.paste(tile(cy, 480, 270), (40, y + 35))
        txt(40, y + 345, f"{cyms:.2f} ms", 29, FG, True)
        txt(40, y + 394, "上限 128 spp   ·   自适应 0.05", 22, SOFT)
        txt(40, y + 434, "高质量颜色网络   ·   准确预滤", 22, SOFT)
        txt(40, y + 474, f"10 倍预算    {cyms / 10:.2f} ms", 22, GOLD)
        for j, q in enumerate(sorted(choices, key=lambda a: int(a["glossy"]))):
            r = select(q)
            x = 544 + 504 * j
            assert float(r["cy_ms"]) == cyms
            label = [
                "新内核   ·   产品 8",
                "新内核   ·   同深度 12",
            ][j]
            txt(x, y, label, 26, FG, True)
            a = image(d / sc / (q["mode"] + "_4051") / "linear.f32", 1280, 720)
            poster.paste(tile(a, 480, 270), (x, y + 35))
            price = f"{float(r['speed']):.2f}×" if r["speed"] else "未过线"
            txt(
                x,
                y + 345,
                f"{float(r['ms']):.2f} ms     {price}",
                29,
                MINT if r["speed"] else GOLD,
                True,
            )
            txt(
                x,
                y + 394,
                f"线性 {float(r['worst_pct']):.3f}%   ·   能量 {float(r['worst_bias_pct']):.3f}%",
                22,
                SOFT,
            )
            txt(
                x,
                y + 434,
                f"追踪 {float(r['trace_ms']):.1f}   /   降噪 {float(r['denoise_ms']):.1f}   /   其他 {float(r['other_ms']):.1f} ms",
                21,
                SOFT,
            )
            txt(
                x,
                y + 474,
                f"{r['mode']}    ·    平均 {float(r['avg_spp']):.2f} spp",
                21,
                SOFT,
            )
            films = [v for v in seeds if v["scene"] == sc and v["mode"] == q["mode"]]
            assert sorted(int(v["seed"]) for v in films) == [1013, 2027, 4051]
            matching = [
                item
                for item in batch["jobs"]
                if item["scene"] == sc and item["mode"].rsplit("_", 1)[0] == q["mode"]
            ]
            assert len(matching) == 3 and all(
                item["settings"] == matching[0]["settings"] for item in matching
            )
            if j == 1:
                z = 1552
                txt(z, y, "同深度 12 与 Cycles 的绝对差 × 5", 25, FG, True)
                poster.paste(tile(np.abs(cy - a) * 5, 480, 270), (z, y + 35))
                txt(z, y + 345, "线性差值放大后统一映射", 25, FG, True)
                txt(z, y + 394, "误差按原始线性图计算", 22, SOFT)
                txt(z, y + 434, "第 89 轮设备恢复，全批计时撤销", 22, SOFT)
                txt(z, y + 474, "不列原路径倍数", 22, SOFT)
            if r["speed"]:
                flags = {
                    "NB_DEVICE": "gpu",
                    "NB_WAVEFRONT": "1",
                    "NB_RENDER_CORE": "1",
                    "NB_DENOISER": "quality",
                    "NB_CORE_DIFFUSE": "0",
                    "NB_CORE_PACED": "1",
                    **{
                        k: v
                        for k, v in matching[0]["settings"].items()
                        if k.startswith("NB_")
                    },
                }
                profiles.append(
                    {
                        "scene": sc,
                        "mode": q["mode"],
                        "spp": int(r["spp"]),
                        "width": 1280,
                        "height": 720,
                        "denoise": True,
                        "glossy": int(q["glossy"]),
                        "environment": flags,
                        "threads": 5,
                        "seeds": [1013, 2027, 4051],
                        "linear_worst_pct": float(r["worst_pct"]),
                        "energy_worst_pct": float(r["worst_bias_pct"]),
                    }
                )
            results.append(
                {
                    **q,
                    "cy_ms": cyms,
                    "ms": r["ms"],
                    "trace_ms": r["trace_ms"],
                    "denoise_ms": r["denoise_ms"],
                    "den_median_ms": r["den_median_ms"],
                    "other_ms": r["other_ms"],
                    "avg_spp": r["avg_spp"],
                    "worst_pct": r["worst_pct"],
                    "worst_bias_pct": r["worst_bias_pct"],
                    "vs_cycles": r["speed"],
                    "lowest_seed_ms": min(float(v["ms"]) for v in films),
                    "highest_seed_ms": max(float(v["ms"]) for v in films),
                }
            )
        if i == 0:
            dr.line((40, y + 506, 2030, y + 506), fill="#334457")
    txt(
        40,
        1240,
        "光泽反弹上限分别为 8 与 12。所有结果含分块、主动让出、读回和降噪。倍数为 Cycles 用时除以对应整帧时间，超线不计。",
        23,
        SOFT,
    )
    (out / "profiles.json").write_text(
        json.dumps(
            {"revision": "0454b88a1c6e", "opt_in": True, "selected": profiles}, indent=2
        )
        + "\n"
    )
    poster.save(out / "confirm.png")
    save(out / "confirmation.csv", results)


if __name__ == "__main__":
    report(Path(sys.argv[1]).resolve())
