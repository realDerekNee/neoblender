"""Build measured full-size AgX comparisons and hot-frame run plots offline."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from paired_pacing import save
from physics_r2_report import FG, GOLD, MINT, PANEL, SOFT, canvas, read
from PIL import Image
from trace_agx_check import build
from trace_agx_sheet import convert


def frame(root, n, mode, other=None):
    d = root / f"round{n}"
    source = "Cycles 历史" if 137 <= n <= 145 else "Cycles Metal"
    data = read(d / "seed.csv")
    sc = data[0]["scene"]
    phone = sc == "phone_dark"
    desc = "手机" if phone else "香水"
    targets = [r["seed"] for r in data if r["mode"] == mode]
    assert len(set(targets)) == 3
    if "18427" in targets:
        targets.sort(key=lambda s: s != "18427")
    prior = other or ("refTrim" if phone else "ref48")
    exe = build(True)
    rows = []
    with TemporaryDirectory(dir=exe.parent) as tmp:
        rgba = Path(tmp) / "out.rgba"
        full, _, txt = canvas(2624, 2472)
        txt(
            24,
            46,
            f"{desc}    /    同一 Studio 显示转换    ·    原尺寸 1280 × 720",
            36,
            FG,
            True,
        )
        txt(2600, 46, "AgX    ·    曝光 0    ·    暗角 0.1", 25, SOFT, anchor="rm")
        short, _, tip = canvas(1760, 1480)
        tip(
            28,
            47,
            "镜头台面与金属侧键   /   三颗种子"
            if phone
            else "香水   /   瓶底与边缘高光",
            34,
            FG,
            True,
        )
        tip(1732, 47, "原像素 3 倍    ·    统一 AgX", 23, SOFT, anchor="rm")
        for j, label in enumerate(
            (f"{source}    128 上限", f"对照    {prior}", f"本轮    {mode}")
        ):
            tip(138 + 537 * j, 117, label, 24, MINT if j == 2 else FG, True)
        for i, seed in enumerate(targets):
            cy, _ = convert(exe, d / f"cycles/{sc}_{seed}.f32", rgba, seed)
            job = d / sc / f"{mode}_{seed}"
            old = d / sc / f"{prior}_{seed}"
            if not old.exists():
                old = (
                    root / ("round105" if phone else "round99") / sc / f"{prior}_{seed}"
                )
            a, _ = convert(exe, old / "linear.f32", rgba, seed)
            neo, _ = convert(exe, job / "linear.f32", rgba, seed)
            for src, p in [(old, a), (job, neo)]:
                (png,) = src.glob("*spp.png")
                with Image.open(png) as prod:
                    mismatch = np.count_nonzero(
                        np.asarray(prod.convert("RGBA")) != np.asarray(p)
                    )
                assert not mismatch, (src, mismatch)
                rows.append(
                    {
                        "round": src.parents[1].name,
                        "run": src.name,
                        "mismatch": mismatch,
                    }
                )
            stat = next(r for r in data if r["seed"] == seed and r["mode"] == mode)
            y = 129 + 788 * i
            txt(
                24,
                y - 30,
                f"{source}   ·   128 上限   ·   {seed}     /     {float(stat['cy_ms']):.2f} ms",
                25,
                FG,
            )
            txt(
                1320,
                y - 30,
                f"Neo   ·   {mode}   ·   {stat['spp']} 上限   ·   {seed}     /     {float(stat['ms']):.2f} ms",
                25,
                MINT,
            )
            full.paste(cy, (24, y))
            full.paste(neo, (1320, y))
            top = 152 + 429 * i
            tip(20, top + 174, seed, 25, SOFT)
            for col, pic in enumerate((cy, a, neo)):
                x = 138 + 537 * col
                if phone:
                    clips = [(0, (509, 98, 635, 233)), (393, (741, 230, 782, 365))]
                else:
                    clips = [(0, (593, 369, 702, 504)), (342, (529, 345, 587, 480))]
                for offset, cut in clips:
                    box = pic.crop(cut)
                    short.paste(
                        box.resize((box.width * 3, 405), Image.Resampling.NEAREST),
                        (x + offset, top),
                    )
        tip(
            28,
            1453,
            "左侧镜头间隙和右侧按键分别取固定位置。无局部曝光调整。"
            if phone
            else "两处裁片均采用同一位置与曝光。8192 样本局部参考另见暗区对照。",
            21,
            SOFT,
        )
        full.save(d / "native.png")
        short.save(d / "detail.png")
        save(d / "display.csv", rows)


def timing(d, modes):
    data = read(d / "hot.csv")
    v = [r for r in data if r["mode"] in modes]
    end = 145 + 148 * len(modes)
    plot, draw, txt = canvas(1490, end + 100)
    txt(32, 48, "九次热帧   /   从提交到显示的整帧时间", 32, FG, True)
    txt(1458, 48, "虚线为 100.7 ms    ·    每颗种子三次", 22, SOFT, anchor="rm")
    ticks = [float(t["ms"]) for t in v] + [100.7]
    lo = int(min(ticks) // 5) * 5 - 5
    hi = int(max(ticks) // 5) * 5 + 10

    def x(val):
        return 370 + 1000 * (val - lo) / (hi - lo)

    step = 5 * max(1, (hi - lo + 79) // 80)
    for k in range(lo, hi + 1, step):
        draw.line((x(k), 114, x(k), end), fill=PANEL, width=2)
        txt(x(k) + 12, 99, str(k), 18, SOFT, anchor="rm")
    for j, m in enumerate(modes):
        a = [r for r in v if r["mode"] == m]
        assert len(a) == 9
        y = 137 + j * 148
        txt(28, y + 34, m, 24, FG, True)
        txt(28, y + 70, f"{sum(float(r['ms']) <= 100.7 for r in a)} / 9 达标", 20, SOFT)
        for i, s in enumerate(dict.fromkeys(r["seed"] for r in a)):
            py = y + 36 * i
            txt(330, py, s, 19, SOFT, anchor="rm")
            pts = sorted([float(r["ms"]) for r in a if r["seed"] == s])
            draw.line((x(pts[0]), py, x(pts[-1]), py), fill=SOFT, width=2)
            for k, t in enumerate(pts):
                X = x(t)
                clr = MINT if t <= 100.7 else GOLD
                draw.ellipse(
                    (X - 7, py - 7, X + 7, py + 7), fill=clr, outline="#101924", width=2
                )
            txt(x(pts[-1]) + 15, py, f"{pts[-1]:.1f}", 17, FG)
        draw.line((22, y + 110, 1466, y + 110), fill=PANEL, width=2)
    for y in range(110, end, 15):
        draw.line((x(100.7), y, x(100.7), y + 8), fill="#d7e2ee", width=2)
    txt(
        30,
        end + 43,
        "标注为各颗种子最慢一帧。帧数不含预热，计入主动让出、降噪、读回和显示。",
        20,
        SOFT,
    )
    plot.save(d / "timing.png")


if __name__ == "__main__":
    root = Path(sys.argv[1])
    n = int(sys.argv[2])
    frame(root, n, sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else None)
    if len(sys.argv) > 5:
        timing(root / f"round{n}", sys.argv[5:])
