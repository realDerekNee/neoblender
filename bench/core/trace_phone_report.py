"""Show same-exposure phone crops and timing for search and confirmation runs."""

import sys
from pathlib import Path

from physics_r2_report import FG, GOLD, MINT, SOFT, canvas, read
from PIL import Image
from product_linear import image, load, tile


def report(root, n, show=None, base="refBase96"):
    d = root / f"round{n}"
    search = n in (101, 103)
    cy = root / "round70/cycles" if search else d / "cycles"
    table = {r["mode"]: r for r in read(d / "speed.csv")}
    seeds = {(r["mode"], r["seed"]): r for r in read(d / "seed.csv")}
    manifest = load(d / "batch.json")
    if n == 103:
        base = "refSplit"
    if show is None:
        if n == 101:
            from trace_independent import plan

            show = plan(root)["primary"]
        else:
            show = manifest["primary"]
    a, b = table[base], table[show]
    scene = b["scene"]
    assert a["cy_ms"] == b["cy_ms"] and scene == a["scene"] == "phone_dark"
    assert a["glossy"] == b["glossy"] == "12"
    ids = [k for mode, k in seeds if mode == show]
    main = b["seed"]
    assert len(ids) == 3 and main in ids
    w = 1824
    panel, draw, txt = canvas(w, 1620)
    txt(
        30, 48, "手机   /   " + ("候选筛选" if search else "独立种子复验"), 36, FG, True
    )
    txt(
        w - 30,
        48,
        f"第 {n} 轮    ·    Metal    /    1280 × 720    /    光泽上限 12",
        24,
        MINT,
        True,
        "rm",
    )
    draw.line((30, 90, w - 30, 90), fill="#374353", width=1)
    for i, (name, r) in enumerate(
        zip(["Cycles   ·   128 上限", base, show], [None, a, b], strict=True)
    ):
        x = 30 + 594 * i
        color = FG if i < 2 else MINT
        txt(x, 125, name, 26, color, True)
        ms = float(r["ms"] if r else b["cy_ms"])
        txt(x + 576, 125, f"{ms:.1f} ms", 24, color, True, "rm")

        def frame(s, i=i, name=name):
            path = (
                cy / f"{scene}_{s}.f32"
                if not i
                else d / scene / f"{name}_{s}/linear.f32"
            )
            return image(path, 1280, 720)

        panel.paste(tile(frame(main), 576, 324), (x, 160))
        if r:
            info = f"平均 {float(r['avg_spp']):.2f} spp    ·    最差线性 {float(r['worst_pct']):.3f}%"
            tag = f"{float(r['speed']):.2f}×" if r["speed"] else "未过"
            txt(x + 576, 521, tag, 24, MINT if r["speed"] else GOLD, True, "rm")
        else:
            info = f"全图种子 {main}    ·    自适应 0.05    ·    高质量降噪"
        txt(x, 521, info, 21, SOFT)
        for j, s in enumerate(ids):
            y = 570 + 323 * j
            rgb = frame(s)
            # Two disjoint crops at exactly the same scale in every cell.
            lens = tile(rgb[71:247, 488:664], 264, 264)
            edge = tile(rgb[246:422, 703:795], 138, 264)
            back = tile(rgb[405:581, 565:657], 138, 264)
            panel.paste(lens, (x, y))
            panel.paste(edge, (x + 282, y))
            panel.paste(back, (x + 438, y))
            if i:
                stat = seeds[(name, s)]
                line = f"线性 {float(stat['raw_pct']):.3f}%    能量 {float(stat['bias_pct']):+.3f}%"
                txt(x, y + 290, line, 21, FG)
                t = stat["ms"]
            else:
                txt(x, y + 290, f"种子 {s}    ·    镜头、侧键和背板", 21, FG)
                t = seeds[(show, s)]["cy_ms"]
            txt(x + 576, y + 290, f"{float(t):.1f} ms", 21, SOFT, False, "rm")
    draw.line((30, 1545, w - 30, 1545), fill="#374353", width=1)
    txt(
        30,
        1583,
        "局部均放大 1.5 倍，统一曝光。每颗种子取三张热帧中位数，表头再取三颗中位数。误差在全幅线性 RGB 上计算。",
        22,
        SOFT,
    )
    panel.save(d / "compare.png")

    # Preserve native pixels for the smaller preview above.
    full = Image.new("RGB", (3 * 1280, 720))
    for i, k in enumerate([None, base, show]):
        src = (
            cy / f"{scene}_{main}.f32"
            if k is None
            else d / scene / f"{k}_{main}/linear.f32"
        )
        full.paste(tile(image(src, 1280, 720), 1280, 720), (1280 * i, 0))
    full.save(d / "phone.png")


if __name__ == "__main__":
    report(Path(sys.argv[1]), int(sys.argv[2]), *sys.argv[3:])
