"""One-page summary from the priced phone runs and one bounded perfume run."""

import sys
from pathlib import Path

import numpy as np
from physics_r2_report import FG, GOLD, MINT, PANEL, SOFT, canvas, read
from product_linear import image, tile


def series(root, n):
    return {r["mode"]: r for r in read(root / f"round{n}/speed.csv")}


def better(rows):
    c = rows["refTrim"]
    return (
        c["qualified"] == "True"
        and float(c["worst_pct"]) <= 5.6
        and float(c["worst_bias_pct"]) <= 1.5
        and float(c["ms"]) < float(rows["refView"]["ms"])
    )


def overview(root, out, final=True):
    r = series(root, 105) if final else None
    n = 105 if final and better(r) else 104
    phone = root / f"round{n}"
    glass = root / "round99"
    data = series(root, n)
    fast = "refTrim" if n == 105 else "refView"
    best = data[fast]
    seed = best["seed"]
    score = float(best["speed"])
    elapsed = float(best["ms"])
    cy = float(best["cy_ms"])
    base = float(data["refBase96"]["ms"])
    assert best["qualified"] == "True" and abs(cy / elapsed - score) < 1e-7
    w = 1800
    pic, draw, txt = canvas(w, 1410)
    txt(44, 50, "NeoBlender    /    单帧速度与暗玻璃", 36, FG, True)
    txt(
        1756,
        50,
        "Mac mini  ·  Metal  ·  1280 × 720  ·  光泽上限 12",
        23,
        SOFT,
        True,
        "rm",
    )
    draw.line((44, 95, 1756, 95), fill="#435367", width=2)

    txt(44, 151, f"手机    /    {score:.2f}×", 37, MINT, True)
    txt(422, 151, f"{elapsed:.2f} ms", 34, FG, True)
    txt(
        1756,
        151,
        f"比第 90 轮配方省 {100 * (1 - elapsed / base):.1f}%    ·    最差线性 {float(best['worst_pct']):.3f}%    ·    最差能量 {float(best['worst_bias_pct']):.3f}%",
        25,
        SOFT,
        False,
        "rm",
    )
    for i, (name, elapsed_ms, label) in enumerate(
        [
            (None, cy, "Cycles Metal"),
            ("refBase96", base, "第 90 轮配方"),
            (fast, elapsed, f"第 {n} 轮    /    {fast}"),
        ]
    ):
        x = 44 + i * 580
        q = (
            phone / "cycles" / f"phone_dark_{seed}.f32"
            if not i
            else phone / f"phone_dark/{name}_{seed}/linear.f32"
        )
        rgb = image(q, 1280, 720)
        pic.paste(tile(rgb, 552, 311), (x, 203))
        inset = tile(rgb[71:243, 490:662], 149, 149)
        draw.rectangle((x + 10, 347, x + 164, 501), fill="#486075")
        pic.paste(inset, (x + 13, 350))
        txt(x, 552, label, 24, FG, True)
        txt(
            x + 552, 552, f"{elapsed_ms:.2f} ms", 23, MINT if i == 2 else FG, True, "rm"
        )
    txt(
        44,
        608,
        f"同批种子 {seed} 的成片，左下角为镜头局部。表中耗时取三颗种子的热帧中位数，包含主动让出和显示。",
        22,
        SOFT,
    )
    x = 44
    colors = (MINT, "#739ee6", "#bd99de")
    scale = 1580 / max(cy / 10, elapsed)
    for k, title, col in zip(
        ("trace_ms", "denoise_ms", "other_ms"),
        ("追踪", "降噪", "其他"),
        colors,
        strict=True,
    ):
        dx = float(best[k]) * scale
        draw.rectangle((x, 650, x + dx, 675), fill=col)
        x += dx
    marker = 44 + cy / 10 * scale
    draw.line((marker, 638, marker, 688), fill=GOLD, width=4)
    for i, (field, label, col) in enumerate(
        zip(
            ("trace_ms", "denoise_ms", "other_ms"),
            ("追踪", "降噪", "其他"),
            colors,
            strict=True,
        )
    ):
        txt(44 + i * 345, 722, f"{label}  {float(best[field]):.2f} ms", 24, col, True)
    txt(1756, 722, f"金线为当批 10 倍预算  {cy / 10:.2f} ms", 24, GOLD, True, "rm")

    draw.line((44, 770, 1756, 770), fill="#435367", width=2)
    flux = read(glass / "flux.csv")
    rows = [z for z in flux if z["stage"] == "out"]
    worst = max(abs(float(z["raw_pct"])) for z in rows)
    gr = series(root, 99)["ref48"]
    txt(44, 824, "香水    /    暗区成片对原图", 35, MINT, True)
    txt(550, 824, f"最差 {worst:.2f}%", 34, FG, True)
    txt(
        1756,
        824,
        f"Neo {float(gr['ms']):.0f} ms    ·    Cycles {float(gr['cy_ms']):.0f} ms    ·    {float(gr['speed']):.2f}×",
        24,
        GOLD,
        True,
        "rm",
    )
    crops = np.load(glass / "crops.npz")
    s = gr["seed"]
    target = np.mean([crops["cycles_" + str(i)] for i in (8311, 15493, 23887)], axis=0)
    for j, (label, v) in enumerate(
        [
            ("原始 RGB", crops[f"stage_{s}_raw"]),
            ("OIDN", crops[f"stage_{s}_oidn"]),
            ("校正成片", crops[f"stage_{s}_out"]),
            ("8192 × 3 均值", target),
        ]
    ):
        x = 44 + 237 * j
        pic.paste(tile(4 * v, 219, 256), (x, 883))
        txt(x, 1173, label, 23, MINT if j == 2 else FG, True)
    for i, (x, name) in enumerate(
        [
            (1016, "种子"),
            (1293, "OIDN 对原图"),
            (1514, "成片对原图"),
            (1747, "成片对参考"),
        ]
    ):
        txt(x, 904, name, 20, SOFT, True, "rm" if i else "lm")
    for j, row in enumerate(rows):
        y = 968 + j * 76
        if j % 2 == 0:
            draw.rounded_rectangle((996, y - 33, 1756, y + 33), radius=8, fill=PANEL)
        net = next(z for z in flux if z["stage"] == "oidn" and z["seed"] == row["seed"])
        txt(1016, y, row["seed"], 23, FG, True)
        for x, z, field, color in (
            (1293, net, "raw_pct", GOLD),
            (1514, row, "raw_pct", MINT),
            (1747, row, "target_pct", SOFT),
        ):
            txt(x, y, f"{float(z[field]):+.2f}%", 23, color, True, "rm")
    txt(
        44,
        1238,
        f"种子 {s}，暗区 59 × 69 像素统一提亮两档。表中均值来自线性 RGB。校正复用同一份原图，不追加光线。",
        22,
        SOFT,
    )
    txt(
        44,
        1285,
        "三颗成片与各自原图的均值差均小于 2%，其中两颗相对高采样参考仍偏亮。小块补采未发生设备恢复。",
        22,
        SOFT,
    )
    draw.line((44, 1330, 1756, 1330), fill="#435367", width=1)
    txt(
        44,
        1369,
        "物理及产品各 45/45    ·    小灯各 6/6    ·    空间各 7/9    ·    完整口径及逐种子数据见报告",
        21,
        FG,
    )
    txt(1756, 1369, "explore/renderer-core", 21, SOFT, True, "rm")
    pic.save(out)
    print(n, fast, score, base / elapsed)


if __name__ == "__main__":
    overview(Path(sys.argv[1]), Path(sys.argv[2]), "--preview" not in sys.argv)
