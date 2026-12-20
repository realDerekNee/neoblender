"""All nine dark-reference cells are price gates. Keep the own-input residual visible too."""

import sys
from pathlib import Path

from paired_pacing import save
from physics_r2_report import FG, GOLD, MINT, SOFT, canvas, read
from product_linear import image, load
from trace_amber_reference import IDS
from trace_closeup import stat
from trace_flux import refs
from trace_mask_report import inspect
from trace_present import frame
from trace_sparse_cpu import WINDOW


def calculate(root, n):
    d = root / f"round{n}"
    batch = load(d / "batch.json")
    main = batch["primary"]
    table = read(d / "speed.csv")
    raw = read(d / "seed.csv")
    robust = read(d / "robust.csv")
    all_pairs = read(d / "cross_full.csv")
    target = refs(root)
    regions = []
    price = []
    panel, draw, txt = canvas(1664, 850)
    historical = "cycles_baseline" in batch
    txt(
        36,
        56,
        "香水    /    R8 与第 128 轮 Cycles 历史对照"
        if historical
        else "香水    /    同一批 Cycles 与玻璃光路",
        35,
        FG,
        True,
    )
    txt(1628, 56, "第 " + str(n) + " 轮    ·    完整热帧", 23, SOFT, anchor="rm")
    cap = max(max(float(v["ms"]), float(v["cy_ms"])) for v in table)
    cy = float(table[0]["cy_ms"])
    left = 310
    scale = 1000 / cap
    txt(left, 144, f"Cycles Metal      {cy:.2f} ms", 24, FG, True)
    draw.rectangle((left, 182, left + scale * cy, 214), fill="#8496a5")
    keys = ["gpu", "idle", "other", "denoise_ms"]
    colors = [MINT, "#7880be", "#537595", GOLD]

    def stages(y, ts):
        x = left
        for col, k in zip(colors, keys, strict=True):
            x2 = x + scale * ts[k]
            draw.rectangle((x, y, x2, y + 36), fill=col)
            x = x2

    for i, v in enumerate(table):
        name = v["mode"]

        def chosen(rows, name=name):
            return [row for row in rows if row["mode"] == name]

        (summary,) = chosen(robust)
        seeds = chosen(raw)
        assert len(seeds) == 3 and len(chosen(all_pairs)) == 9
        cells = []
        for p in seeds:
            s = p["seed"]
            path = d / "perfume_glass" / f"{name}_{s}"
            color, beauty = [
                image(path / f"linear.{ext}", 1280, 720)[WINDOW].astype(float)
                for ext in ["raw", "f32"]
            ]
            bias = stat(beauty, color)[0]
            for idx, truth in zip(IDS, target, strict=True):
                q = stat(beauty, truth)[0]
                cells.append(
                    {
                        "mode": name,
                        "seed": s,
                        "reference": idx,
                        "raw_bias_pct": stat(color, truth)[0],
                        "post_bias_pct": q,
                        "post_raw_pct": bias,
                        "passed": abs(q) <= 2,
                    }
                )
        regions += cells
        passing = sum(x["passed"] for x in cells)
        ok = v["qualified"] == "True" and int(summary["cross"]) == 9 and passing == 9
        ms = float(v["ms"])
        # Use measured slices for the very same median frame, avoid
        # adding separately aggregated medians.
        times = read(d / "hot.csv")
        best = min(chosen(times), key=lambda x: abs(float(x["ms"]) - ms))
        assert abs(float(best["ms"]) - ms) < 1e-5
        gpu = float(best["gpu"])
        idle = float(best["idle"])
        den = float(best["den"])
        timing = {
            "gpu": gpu,
            "idle": idle,
            "other": ms - gpu - idle - den,
            "denoise_ms": den,
        }
        assert min(timing.values()) >= 0
        row = {
            "mode": name,
            "qualified": ok,
            "cycles_ms": cy,
            "ms": ms,
            "speed": cy / ms if ok and not historical else "",
            **(
                {
                    "cycles_source": batch["cycles_baseline"]["round"],
                    "historical_ratio": cy / ms if ok else "",
                }
                if historical
                else {}
            ),
            "spp": v["avg_spp"],
            "cross": summary["cross"],
            "dark": passing,
            "max_nrmse": max(float(z["nrmse"]) for z in chosen(all_pairs)),
            "max_bias": max(abs(float(z["bias"])) for z in chosen(all_pairs)),
            "dark_worst": max(abs(x["post_bias_pct"]) for x in cells),
            "self_worst": max(abs(x["post_raw_pct"]) for x in cells),
            "trace_ms": best["trace"],
            "tiles": best["commands"],
            "ms_peak": summary["max"],
            "command_peak": v["max_ms"],
            **timing,
        }
        price.append(row)
        y = 294 + 145 * i
        txt(36, y + 15, name, 25, MINT if name == main else FG, True)
        stages(y, timing)
        ratio = ("跨批" if historical else f"{cy / ms:.2f}×") if ok else "未过线"
        txt(1628, y + 18, f"{ms:.2f} ms    {ratio}", 22, FG if ok else GOLD, True, "rm")
        txt(
            left,
            y + 79,
            f"平均 {float(v['avg_spp']):.2f} spp      全幅 {summary['cross']}/9      暗区 {passing}/9      对原图最差 {row['self_worst']:.2f}%      最长命令 {float(v['max_ms']):.2f} ms",
            21,
            SOFT,
        )
    for i, (text, c) in enumerate(
        zip(["GPU 追踪", "主动让出", "主机等待与其他", "降噪"], colors, strict=True)
    ):
        x = left + 286 * i
        draw.rectangle((x, 754, x + 20, 774), fill=c)
        txt(x + 30, 765, text, 21, FG)
    txt(
        36,
        817,
        "含读回和显示。分段取同一中位帧，主机部分含编码、同步和剩余步骤。未过线只列耗时。",
        19,
        SOFT,
    )
    panel.save(d / "budget.png")
    save(d / "regions.csv", regions)
    save(d / "price.csv", price)
    for r in price:
        print(
            r["mode"], r["ms"], r["speed"], r["dark"], r["max_nrmse"], r["self_worst"]
        )
    if n >= 122:
        inspect(root, n, main)
        frame(
            root,
            n,
            main,
            {122: "refMask", 128: "refT48", 132: "refControl", 140: "refControl"}[n],
        )


if __name__ == "__main__":
    calculate(Path(sys.argv[1]), int(sys.argv[2]))
