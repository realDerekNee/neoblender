"""Report the complete crossover, not a selected winning frame or scene."""

import sys
from pathlib import Path

from physics_r2_report import FG, GOLD, MINT, PANEL, SOFT, canvas, read
from trace_panels164 import display, resized
from trace_score161 import SEEDS, load, q


def grab(folder):
    f = folder / load(folder / "actual.json")["film"]
    return q.load(f, (720, 1280, 3))


def strict(d):
    from trace_phone165 import FRESH, HOLD

    seeds = HOLD if d.name == "round167" else FRESH

    rows = read(d / "quality.csv")
    data = read(d / "exact.csv")
    clean = load(d / "observer.json")["clean"]
    passes = [v for v in data if v["speed"]]
    best = (
        min(passes, key=lambda r: float(r["ms"]))
        if passes
        else min(data, key=lambda r: float(r["noise"]))
    )
    tags = list(
        dict.fromkeys(
            [
                "cycles",
                "cap80e085",
                best["tag"],
                "cap128e020",
                "cap128e055" if d.name == "round167" else "cap80e055",
            ]
        )
    )[:4]
    out, draw, t = canvas(2180, 1640)
    t(36, 49, "严格档   /   手机新种子复验", 39, FG, True)
    t(
        2138,
        49,
        "同一张 8192 参考    ·    1280 × 720    ·    同批 Cycles Metal",
        23,
        SOFT,
        False,
        "rm",
    )
    target = float(best["target"])
    for j, key in enumerate(tags):
        x = 36 + j * 534
        info = next((v for v in data if v["tag"] == key), None)
        name = "Cycles  128" if not info else f"Neo  {info['spp']}  /  {info['t']}"
        t(x, 122, name, 27, MINT, True)
        for i, s in enumerate(seeds):
            row = next(v for v in rows if v["tag"] == key and int(v["seed"]) == s)
            yy = 166 + i * 405
            rgb = (
                grab(d / f"{key}-{s}")
                if info
                else q.load(d / f"cycles/phone_dark_{s}.f32", (720, 1280, 3))
            )
            view = display(rgb, s, True)
            out.paste(resized(view, 505), (x, yy))
            t(x, yy + 314, f"{s}    /    {float(row['ms']):.2f} ms", 23, FG, True)
            v = float(row["noise_pct"])
            t(
                x,
                yy + 357,
                f"噪声  {v:.3f}%      偏差  {float(row['bias_pct']):+.3f}%",
                22,
                SOFT if not info else MINT if v <= target else GOLD,
            )
        draw.rounded_rectangle((x, 1400, x + 502, 1532), 14, fill=PANEL)
        if info:
            txt = f"{info['cross']}/9   ·   {float(info['ms']):.2f} ms"
            desc = f"同质  {float(info['speed']):.2f}×" if info["speed"] else "不计倍数"
        else:
            txt = f"最严噪声线   {target:.3f}%"
            desc = f"{float(best['cy_ms']):.2f} ms"
        t(x + 25, 1438, txt, 24, FG, True)
        t(x + 25, 1490, desc, 26, MINT if not info or info["speed"] else GOLD, True)
    t(
        36,
        1591,
        "每档三颗逐一对三张 Cycles 验收。绿色表示该张噪声不超过最严的一张控制图。"
        if clean
        else "此票检测到外部负载，不报速度。",
        23,
        SOFT,
    )
    out.save(d / "phone.png")
    s = seeds[1]
    fig, _, w = canvas(2584, 1510)
    for j, key in enumerate(tags):
        x = 8 + 1288 * (j % 2)
        y = 32 + 752 * (j // 2)
        rgb = (
            grab(d / f"{key}-{s}")
            if key != "cycles"
            else q.load(d / f"cycles/phone_dark_{s}.f32", (720, 1280, 3))
        )
        label = (
            "Cycles 128" if key == "cycles" else "Neo  " + key[3:].replace("e", " / 0.")
        )
        w(x + 10, y - 15, label + "      " + str(s), 20, FG)
        fig.paste(display(rgb, s, True), (x, y))
    fig.save(d / "native.png")


def product(d):
    data = read(d / "summary.csv")
    rows = read(d / "quality.csv")
    clean = load(d / "observer.json")["clean"]
    passed = [v for v in data if v["speed"]]
    sample = (
        min(passed, key=lambda v: float(v["ms"]))
        if passed
        else min(data, key=lambda v: float(v["max_noise"]))
    )
    img, draw, t = canvas(2128, 1530)
    t(30, 42, "手机   /   集成版产品设置", 36, FG, True)
    t(
        2093,
        44,
        "共用 Cycles 8192    ·    线性 RGB    ·    产品档 eq5",
        24,
        SOFT,
        False,
        "rm",
    )
    t(32, 110, "Cycles  256   /   0", 25, MINT, True)
    for i, s in enumerate(SEEDS):
        t(
            555 + i * 522,
            110,
            f"Neo  {sample['spp']}   /   {sample['threshold']}   /   {s}",
            25,
            MINT,
            True,
        )
    for i, s in enumerate([0, *SEEDS]):
        tag = sample["tag"] if i else "cycles"
        r = next(v for v in rows if v["tag"] == tag and int(v["seed"]) == s)
        rgb = grab(d / ("cycles" if i == 0 else f"int-{tag}-{s}"))
        ph = display(rgb, s, True)
        x = 32 + i * 522
        img.paste(resized(ph, 495), (x, 147))
        img.paste(resized(ph.crop((435, 79, 850, 273)), 495), (x, 435))
        t(
            x,
            702,
            f"噪声  {float(r['noise_pct']):.3f}%     均值  {float(r['bias_pct']):+.3f}%",
            23,
            FG,
        )
    t(32, 797, "各档全部三颗都按同一张 Cycles 计时图验收", 29, FG, True)
    t(
        2094,
        797,
        "实测中位数，单位 ms" if clean else "检测到并发负载，本票不计倍数",
        21,
        SOFT if clean else GOLD,
        False,
        "rm",
    )
    marks = [46, 363, 605, 830, 1070, 1340, 1640, 1906]
    for x, s in zip(
        marks,
        [
            "上限 / 阈值",
            "追踪",
            "降噪",
            "整帧",
            "最差噪声",
            "最差通道",
            "通过",
            "同质加速",
        ],
        strict=True,
    ):
        t(x, 886, s, 25, SOFT)
    for j, v in enumerate(data):
        y = 966 + 90 * j
        if not j % 2:
            draw.rounded_rectangle((26, y - 39, 2102, y + 39), 9, fill=PANEL)
        vals = [
            v["spp"] + " / " + v["threshold"],
            *[f"{float(v[k]):.2f}" for k in ("trace", "den", "ms")],
            f"{float(v['max_noise']):.3f}%",
            f"{float(v['rgb']):.3f}%",
            v["passes"] + "/3",
            f"{float(v['speed']):.2f}×" if v["speed"] else "—",
        ]
        for i, (x, s) in enumerate(zip(marks, vals, strict=True)):
            t(x, y, s, 27, (MINT if v["speed"] else GOLD) if i >= 6 else FG, i == 7)
    t(
        36,
        1450,
        f"Cycles  {float(sample['ctrl']):.2f} ms     ·     噪声上限  {float(sample['target']):.3f}%     ·     能量偏差 ≤ 2%     ·     各通道偏差 ≤ 3%",
        23,
        SOFT,
    )
    img.save(d / "product.png")


NAMES = {
    "phone_dark": "手机",
    "perfume_glass": "香水",
    "spring": "Spring",
    "junk": "Junk Shop",
    "classroom": "教室",
    "monster": "Monster",
}


def total(root):
    blocks = [root / f"round{i}" for i in range(162, 165)]
    rows = [r for d in blocks for r in read(d / "summary.csv")]
    assert {r["scene"] for r in rows} == set(NAMES)
    allpairs = [r for d in blocks for r in read(d / "pairs.csv")]
    ready = load(blocks[0] / "decision.json")["default"]
    img, draw, t = canvas(2240, 1516)
    t(44, 58, "四维取样与反射半球裁剪   /   六景交叉复验", 41, FG, True)
    t(
        2190,
        58,
        "全部满足准入" if ready else "没有全部满足准入，默认关闭",
        28,
        MINT if ready else GOLD,
        True,
        "rm",
    )
    t(
        47,
        136,
        "只切换两项开关。点为单对耗时变化，横条为配对中位，向左更快。历史和作废票仅供排查。",
        24,
        SOFT,
    )
    marks = [46, 301, 609, 935, 1290, 1545, 1820, 2042]
    for x, s in zip(
        marks,
        [
            "场景",
            "整帧中位  A → B",
            "整帧变化",
            "配对分布",
            "追踪差值",
            "AB  /  BA",
            "胜出",
            "达标图",
        ],
        strict=True,
    ):
        t(x, 233, s, 26, MINT, True)
    scale = max(2, max(abs(float(j["pct"])) for j in allpairs))
    for i, k in enumerate(
        ["phone_dark", "perfume_glass", "monster", "classroom", "spring", "junk"]
    ):
        y = 338 + i * 173
        v = next(r for r in rows if r["scene"] == k)
        if i % 2 == 0:
            draw.rounded_rectangle((25, y - 70, 2215, y + 80), 14, fill=PANEL)
        n = int(v["pairs"])
        m = float(v["percent"])
        eligible = v.get("source", "measured") == "measured"
        hue = (MINT if m < 0 else GOLD) if eligible else SOFT
        pairs = [r for r in allpairs if r["scene"] == k]
        t(46, y - 8, NAMES[k], 31, FG, True)
        tag = {
            "archive160": "R160 单对",
            "rejected": "故障票 · 作废",
            "measured": "本轮换序",
        }[v.get("source", "measured")]
        t(46, y + 36, tag, 20, SOFT if eligible else GOLD)
        t(301, y, f"{float(v['a']):.1f}  →  {float(v['b']):.1f}", 24, FG)
        t(609, y, f"{m:+.2f}%", 29, hue, True)
        base = 1020
        f = 207 / scale
        draw.line((base - 210, y, base + 210, y), fill="#344457", width=2)
        draw.line((base, y - 57, base, y + 57), fill=SOFT, width=2)
        draw.line((base, y, base + round(m * f), y), fill=hue, width=14)
        for j, p in enumerate(pairs):
            v1 = float(p["pct"])
            x = base + round(v1 * f)
            yi = y + round((j - (n - 1) / 2) * 18)
            draw.ellipse(
                (x - 5, yi - 5, x + 5, yi + 5),
                fill=(MINT if v1 < 0 else GOLD) if eligible else SOFT,
                outline=FG,
            )
        t(1290, y, f"{float(v['paired_trace']):+.2f} ms", 24, FG)
        t(
            1525,
            y,
            f"{float(v['order_ab']):+.2f} / {float(v['order_ba']):+.2f}%"
            if v["order_ba"]
            else "单向",
            23,
            SOFT if v["stable"] == "True" else GOLD,
        )
        t(1820, y, f"{v['wins']}/{n}", 25, FG)
        t(
            2042,
            y,
            f"{v['passes']}/{v['tested']}" if int(v["tested"]) else "未计分",
            25,
            MINT if v["passes"] == v["tested"] and int(v["tested"]) else GOLD,
        )
    t(
        47,
        1375,
        "A 关闭    ·    B 开启    ·    时间单位 ms    ·    取整帧配对比值的中位，追踪和整帧各自独立汇总。",
        23,
        SOFT,
    )
    t(
        47,
        1434,
        "达标图包含 A 和 B。未计分表示缺少计划内的同工程参考。香水与 Junk Shop 的存档对照另列，不能用于计时。",
        23,
        SOFT,
    )
    img.save(root / "round162/suite.png")


if __name__ == "__main__":
    base = Path(sys.argv[1]).resolve()
    k = int(sys.argv[2])
    if k == 162:
        total(base)
    elif k in (165, 167):
        strict(base / f"round{k}")
    elif k == 166:
        product(base / "round166")
