"""Report the complete crossover, not a selected winning frame or scene."""

import sys
from pathlib import Path
from statistics import median

from physics_r2_report import FG, GOLD, MINT, PANEL, SOFT, canvas, read
from trace_panels164 import display, resized
from trace_score161 import SEEDS, load, q


def grab(folder):
    f = folder / load(folder / "actual.json")["film"]
    return q.load(f, (720, 1280, 3))


def layers(d):
    rows = read(d / "compare.csv")
    img, draw, t = canvas(2020, 1366)
    t(35, 48, "集成着色   /   三种实现的同种子对照", 36, FG, True)
    t(
        1980,
        48,
        "手机  1280 × 720    ·    同一二进制    ·    3 个顺序",
        22,
        SOFT,
        False,
        "rm",
    )
    for i, key in enumerate("ABC"):
        x = 35 + 658 * i
        a = sorted(
            [r for r in rows if r["arm"] == key],
            key=lambda v: SEEDS.index(int(v["seed"])),
        )
        row = ["原实现", "重用加权层积分", "再共享出射系数"][i]
        t(x, 116, key + "   " + row, 27, MINT, True)
        for j, r in enumerate(a):
            s = int(r["seed"])
            y = 159 + 304 * j
            view = display(grab(d / f"int-{key}-{s}"), s, True)
            img.paste(resized(view, 432), (x, y))
            crop = view.crop((466, 73, 666, 273))
            img.paste(resized(crop, 183), (x + 440, y + 28))
            t(
                x,
                y + 270,
                f"{s}   /   追踪 {float(r['trace']):.2f} ms     整帧 {float(r['ms']):.2f} ms",
                21,
                SOFT,
            )
        draw.rounded_rectangle((x, 1095, x + 615, 1315), 14, fill=PANEL)
        m = {k: median(float(z[k]) for z in a) for k in ("ms", "trace", "gpu")}
        t(x + 24, 1134, f"中位追踪  {m['trace']:.2f} ms", 28, FG, True)
        t(
            x + 24,
            1187,
            f"其中设备  {m['gpu']:.2f} ms      整帧  {m['ms']:.2f} ms",
            22,
            SOFT,
        )
        n = sum(z["identical"] == "True" for z in a)
        t(
            x + 24,
            1245,
            f"与 A 线性图逐字节一致   {n}/3",
            25,
            MINT if n == 3 else GOLD,
            True,
        )
        t(
            x + 24,
            1287,
            f"最大通道绝对差   {max(float(z['peak']) for z in a):.6g}",
            19,
            SOFT,
        )
    img.save(d / "layers.png")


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
    ready = all(z["ready"] == "True" for z in rows)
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
        "每对只切换两项开关。点是单对的整帧变化，横条是配对变化的中位，向左为更快。",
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
        hue = MINT if m < 0 else GOLD
        pairs = [r for r in allpairs if r["scene"] == k]
        t(46, y, NAMES[k], 31, FG, True)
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
                fill=MINT if v1 < 0 else GOLD,
                outline=FG,
            )
        t(1290, y, f"{float(v['paired_trace']):+.2f} ms", 24, FG)
        t(
            1545,
            y,
            f"{float(v['order_ab']):+.1f} / {float(v['order_ba']):+.1f}%",
            23,
            SOFT if v["stable"] == "True" else GOLD,
        )
        t(1820, y, f"{v['wins']}/{n}", 25, FG)
        t(
            2042,
            y,
            f"{v['passes']}/{v['tested']}",
            25,
            MINT if v["passes"] == v["tested"] else GOLD,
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
        "达标图包含 A 和 B。每张须对全部适用的 Cycles 控制通过噪声与偏差门槛，香水还需通过局部细节验收。",
        23,
        SOFT,
    )
    img.save(root / "round162/suite.png")


if __name__ == "__main__":
    base = Path(sys.argv[1]).resolve()
    k = int(sys.argv[2])
    if k == 162:
        total(base)
    elif k == 165:
        layers(base / "round165")
    elif k == 166:
        product(base / "round166")
