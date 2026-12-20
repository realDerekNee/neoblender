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
    cross = read(out / "cross.csv")
    profiles = []
    reserves = []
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
            if j == 1:
                z = 1552
                txt(z, y, "同深度 12 与 Cycles 的绝对差 × 5", 25, FG, True)
                poster.paste(tile(np.abs(cy - a) * 5, 480, 270), (z, y + 35))
                samples = [
                    v for v in cross if v["scene"] == sc and v["mode"] == q["mode"]
                ]
                assert len(samples) == 9
                passed = sum(v["within"] == "True" for v in samples)
                worst = max(float(v["nrmse_pct"]) for v in samples)
                txt(
                    z,
                    y + 345,
                    f"同深度交叉配对    {passed}/9",
                    25,
                    MINT if passed == 9 else GOLD,
                    True,
                )
                txt(z, y + 394, f"交叉最差线性 {worst:.3f}%", 22, SOFT)
                txt(z, y + 434, "三张 Neo 分别对三张 Cycles", 22, SOFT)
                txt(z, y + 474, "只作敏感性检查，不参与选档", 22, SOFT)
                full, _, caption = canvas(2640, 934)
                caption(
                    32,
                    52,
                    f"{TITLES[sc]}    /    Cycles Metal    ·    上限 128 spp",
                    34,
                    FG,
                    True,
                )
                caption(
                    1328,
                    52,
                    f"Neo Metal    /    {q['mode']}    ·    上限 {r['spp']} spp",
                    34,
                    FG,
                    True,
                )
                for offset, part in [(32, cy), (1328, a)]:
                    full.paste(tile(part, 1280, 720), (offset, 102))
                f = next(v for v in films if v["seed"] == "4051")
                caption(
                    32,
                    876,
                    "种子 4051    ·    每侧原尺寸 1280 × 720    ·    光泽反弹上限 12    ·    相同显示变换",
                    26,
                    SOFT,
                )
                caption(
                    2604,
                    876,
                    f"本张线性 {float(f['raw_pct']):.3f}%    ·    能量 {float(f['bias_pct']):+.3f}%",
                    26,
                    FG,
                    True,
                    "rm",
                )
                full.save(out / (sc + ".png"))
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
    for q in menu:
        sc, mode = q["scene"], q["mode"]
        (r,) = [v for v in scores if v["mode"] == mode and v["scene"] == sc]
        if not r["speed"]:
            continue
        assert r["qualified"] == "True" and r["glossy"] == q["glossy"]
        runs = [load(d / sc / f"{mode}_{s}" / "plan.json") for s in (1013, 2027, 4051)]
        assert all(item["sha256"] == batch["sha"] for item in runs)

        def environment(run):
            return {
                k: v
                for k, v in run["flags"].items()
                if (k.startswith("NB_") or k == "RAYON_NUM_THREADS")
                and k not in {"NB_DEBUG", "NB_OIDN_DEBUG"}
            }

        flags = environment(runs[0])
        assert all(
            environment(other) == flags and other["input"] == runs[0]["input"]
            for other in runs
        )
        assert flags["NB_RENDER_CORE"] == flags["NB_CORE_PACED"] == "1"
        group = profiles if q["role"] == "primary" else reserves
        group.append(
            {
                "scene": sc,
                "scene_sha256": runs[0]["input"],
                "mode": mode,
                "role": q["role"],
                "spp": int(r["spp"]),
                "width": 1280,
                "height": 720,
                "denoise": True,
                "glossy": int(q["glossy"]),
                "environment": flags,
                "threads": int(flags["RAYON_NUM_THREADS"]),
                "seeds": [1013, 2027, 4051],
                "linear_worst_pct": float(r["worst_pct"]),
                "energy_worst_pct": float(r["worst_bias_pct"]),
                "cross_within": sum(
                    v["within"] == "True"
                    for v in cross
                    if v["scene"] == sc and v["mode"] == mode
                ),
            }
        )
    (d / "reserves.json").write_text(
        json.dumps(
            {"revision": "0454b88a1c6e", "opt_in": True, "reserves": reserves}, indent=2
        )
        + "\n"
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
