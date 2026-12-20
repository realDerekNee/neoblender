"""Publish measured per-setting frontier and a same-hot-frame cost chart, no rendering."""

import sys
from pathlib import Path

from physics_r2_report import FG, GOLD, MINT, PANEL, SOFT, canvas, read
from product_linear import load
from trace_panels import TITLES


def chart(d, n, rows):
    colors = ("#78b9f2", MINT, "#c4a1fe")
    w = 1610
    out, dr, text = canvas(w, 230 + len(rows) * 68)
    text(36, 52, f"第 {n} 轮    /    同画质的时间预算", 37, FG, True)
    text(1570, 50, "竖线为 Cycles 用时的十分之一", 22, GOLD, False, "rm")
    groups = [
        (36, "场景"),
        (148, "方案"),
        (362, "分段时间"),
        (1000, "追踪"),
        (1110, "降噪"),
        (1217, "其他"),
        (1334, "整帧 ms"),
        (1456, "线性"),
        (1570, "倍数"),
    ]
    for i, (x, t) in enumerate(groups):
        text(
            x,
            120,
            t,
            22,
            colors[i - 3] if 3 <= i <= 5 else SOFT,
            True,
            "lm" if i < 3 else "rm",
        )
    scale = 515 / max(float(r["ms"]) for r in rows)
    for i, r in enumerate(rows):
        y = 173 + i * 68
        if not i % 2:
            dr.rounded_rectangle((22, y - 30, w - 22, y + 30), 10, fill=PANEL)
        text(36, y, TITLES[r["scene"]], 23)
        text(148, y, r["mode"], 22, FG, True)
        x = 362.0
        for k, (field, col) in enumerate(
            zip(["trace_ms", "denoise_ms", "other_ms"], colors, strict=True)
        ):
            v = float(r[field])
            assert v >= 0
            dx = v * scale
            dr.rectangle((x, y - 10, x + dx, y + 10), fill=col)
            text(groups[3 + k][0], y, f"{v:.1f}", 23, FG, False, "rm")
            x += dx
        assert abs((x - 362) / scale - float(r["ms"])) < 1e-5
        mark = 362 + 0.1 * float(r["cy_ms"]) * scale
        dr.line((mark, y - 19, mark, y + 19), fill=GOLD, width=3)
        text(1334, y, f"{float(r['ms']):.1f}", 23, FG, True, "rm")
        text(1456, y, f"{float(r['worst_pct']):.2f}%", 21, SOFT, False, "rm")
        label = f"{float(r['speed']):.2f}×" if r["speed"] else "未过"
        text(1570, y, label, 22, MINT if r["speed"] else GOLD, True, "rm")
    text(
        36,
        out.height - 35,
        "单位为毫秒。三段取自同一张实测热帧，线性误差取最差单张。ref 为同深度 12，其余光泽上限为 8。",
        22,
        SOFT,
    )
    out.save(d / "budget.png")


def report(root, n):
    d = root / f"round{n}"
    rows = read(d / "speed.csv")
    seeds = read(d / "seed.csv")
    jobs = load(d / "batch.json")["jobs"]
    assert len(rows) * 3 == len(seeds) == len(jobs)
    groups = {(r["scene"], r["mode"]): r for r in rows}
    details = []
    for k, r in groups.items():
        scene, mode = k
        matches = [
            j
            for j in jobs
            if j["scene"] == scene and j["mode"].rsplit("_", 1)[0] == mode
        ]
        a = matches[0]["settings"]
        assert all(j["settings"] == a for j in matches)
        records = [v for v in seeds if (v["scene"], v["mode"]) == k]
        assert len(records) == 3
        assert len({v["first_check"] for v in records}) == 1
        first = records[0]["first_check"]
        flag = (
            "原路径"
            if mode.startswith(("old", "refOld"))
            else "联合"
            if a.get("NB_CORE_NET") == "joint"
            else "反照率"
        )
        fmt = [
            TITLES[scene],
            mode,
            r["glossy"],
            f"{first} / {r['spp']}",
            a["NB_ADAPTIVE"],
            flag,
            f"{float(r['avg_spp']):.2f}",
            f"{float(r['worst_bias_pct']):.3f} / {float(r['worst_pct']):.3f}%",
            f"{float(r['den_median_ms']):.2f}",
            f"{float(r['ms']):.2f}",
            f"{float(r['speed']):.2f}×" if r["speed"] else "未过",
        ]
        details.append("| " + " | ".join(fmt) + " |")
    chart(d, n, rows)
    counts = read(d / "counters.csv")
    assert len(counts) == len(jobs) and not any(
        float(x[k]) != 0
        for x in counts
        for k in ["traversal", "shadow", "bounce", "drift"]
    )
    assert all(r["same_schedule"] == "True" for r in seeds)
    cost = load(d / "lease.json")["seconds"]
    frames = sum(int(x["n"]) for x in counts)
    tr = max(float(x["max_ms"]) for x in rows)
    guide = max(float(x["max_guide_ms"]) for x in rows)
    values = {
        s: next(float(r["cy_ms"]) for r in rows if r["scene"] == s)
        for s in TITLES
        if any(r["scene"] == s for r in rows)
    }
    data = [
        f"## 第 {n} 轮全部实测点",
        "",
        "![分段时间](budget.png)",
        "",
        "| 场景 | 配置 | 光泽 | 首检 / 上限 | 阈值 | 辅助预滤 | 平均 spp | 最差能量 / 线性 | 降噪 ms | 整帧 ms | 对 Cycles |",
        "|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|",
        *details,
        "",
        "实测 Cycles Metal 高质量、准确预滤，1280×720，128 spp 上限，自适应 0.05。"
        + "，".join(
            f"{TITLES[s]} {v:.2f} ms，10 倍预算 {v / 10:.2f} ms"
            for s, v in values.items()
        )
        + "。两边均不钳制、不过滤光泽。Cycles 的光泽上限为 12。Neo 只把 ref 开头的配置设为 12，产品默认 8。",
        "",
        "每种子预热一张，三张热帧取中位数，再对三颗种子取中位数。计入追踪、读回、整段降噪与主动让出时间，不含进程启动、导出和预热。表中降噪独立取中位数，成本图则拆开同一张中位整帧。倍数仅计双种子均值和三张逐张均过线的点，能量绝对误差 ≤2%，线性 NRMSE ≤6%。",
        "",
        f"本轮 FIFO 持有 {cost:.2f} 秒。Neo 共 {frames} 帧，遍历、阴影、弹射上限触发均为 0，回退、恢复重试、重复像素漂移均为 0。主追踪最长一条 {tr:.3f} ms。"
        + (
            f"分块镜面辅助图最长一条 {guide:.3f} ms。"
            if guide
            else "本轮没有独立的镜面辅助图命令。"
        )
        + "时长由 Metal 完成时间戳读取，无法抢占已经提交的命令。",
        "",
        "[预先计划](PLAN.md) · [整帧与分段](speed.csv) · [逐种子](seed.csv) · [计数器](counters.csv) · [逐次命令与回执](evidence.zip)",
    ]
    (d / "TABLE.md").write_text("\n".join(data) + "\n")
    print(cost, frames, tr, guide)


if __name__ == "__main__":
    report(Path(sys.argv[1]).resolve(), int(sys.argv[2]))
