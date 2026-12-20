"""Read-only offline plots from unscaled linear HDRs and the matched Studio view."""

import sys
from pathlib import Path
from statistics import median

import numpy as np
from physics_r2_report import FG, GOLD, MINT, SOFT, canvas, read
from PIL import Image
from trace_agx_check import build
from trace_agx_sheet import convert
from trace_detail_gate import SCENE, SEEDS, WINDOW, image, refs
from trace_glass_tilt import WORK


def tile(a, zoom=4):
    # Fixed exposure x6, fixed power law for this dark linear crop only
    p = Image.fromarray(
        np.uint8(np.clip(np.maximum(0, a * 6) ** (1 / 2.2) * 255 + 0.5, 0, 255))
    )
    return p.resize((p.width * zoom, p.height * zoom), Image.Resampling.NEAREST)


def preview(root):
    d = root / "round147"
    truth = refs(root).mean(0)
    page, _, put = canvas(1360, 1132)
    put(36, 48, "香水瓶底   /   分开追踪稀有的二次反射", 33, FG, True)
    put(
        36,
        94,
        "直接看线性颜色，统一增加曝光 6 倍并做 1/2.2 幂变换。59 × 69 像素，最近邻放大四倍。",
        21,
        SOFT,
    )
    for i, label in enumerate(
        [
            "Cycles 8192 × 3 均值",
            "Cycles 128 成片",
            "原内核 32 档成片",
            "CPU 64 原始",
            "CPU 64 分支采样",
        ]
    ):
        put(45 + 259 * i, 143, label, 19, MINT if i == 4 else FG, True)
    for j, s in enumerate(SEEDS):
        top = 171 + j * 317
        p = root / "round128"
        panels = [
            truth,
            image(p / f"cycles/{SCENE}_{s}.f32")[WINDOW],
            image(p / SCENE / f"refT32_{s}/linear.f32")[WINDOW],
        ]
        for mode in ["native", "half"]:
            panels.append(
                np.fromfile(WORK / f"base-{s}-{mode}/64", "<f4").reshape(69, 59, 9)[
                    :, :, :3
                ]
            )
        for i, a in enumerate(panels):
            page.paste(tile(a), (43 + i * 259, top))
        put(43, top + 292, f"种子 {s}", 18, GOLD)
        put(1079, top + 292, "未降噪，不计时", 18, SOFT)
    page.save(d / "probe.png")


def timing(d):
    rows = read(d / "hot.csv")
    page, draw, put = canvas(1490, 828)
    put(48, 55, "同一次排队的香水   /   两版交替，三颗种子再倒序", 36, FG, True)
    put(
        48,
        106,
        "单点为一帧，短横线为三次热帧中位。包含读回、主动让出、降噪和显示。",
        24,
        SOFT,
    )
    put(1235, 100, "R7", 26, GOLD, True)
    put(1345, 100, "R8", 26, MINT, True)

    def y(a):
        return 675 - (a - 650) * 0.81

    for t in range(700, 1301, 100):
        put(90, y(t), str(t), 18, SOFT, False, "rm")
        draw.line((110, y(t), 1436, y(t)), fill="#345068", width=1)
    for i in range(6):
        start = 129 + i * 218
        for slot in (0, 1):
            g = [r for r in rows if int(r["step"]) == i and int(r["slot"]) == slot]
            x = start + slot * 94
            ms = [float(r["ms"]) for r in g]
            m = median(ms)
            col = GOLD if g[0]["version"] == "R7" else MINT
            for k, t in enumerate(ms):
                x0 = x + 12 + 22 * k
                draw.ellipse((x0 - 6, y(t) - 6, x0 + 6, y(t) + 6), col)
            draw.line((x, y(m), x + 69, y(m)), col, 3)
            put(x + 4, 700, f"{m:.0f}", 22, col, True)
        put(start + 16, 752, "种子 " + g[0]["seed"], 21, FG, True)
    put(
        44,
        795,
        "毫秒   ·   历史差额 195.03 ms，六组中位数的配对平均差 +1.04 ms。12 组输出哈希全部吻合。",
        20,
        SOFT,
    )
    page.save(d / "time.png")


def views(root, n, label):
    out = root / f"round{n}"
    exe = build(True)
    truth = refs(root).mean(0)
    panel, _, put = canvas(1470, 1095)
    put(35, 43, "瓶底矩形边与倒影   /   原始路径和重建成片", 31, FG, True)
    put(
        35,
        88,
        "左侧四列为同一线性显示，曝光 ×6，最近邻放大四倍。右侧三列沿用 Studio 显示，亮边放大两倍。",
        20,
        SOFT,
    )
    titles = [
        "8192 × 3 均值",
        "先前成片",
        "本轮未滤波",
        "本轮成片",
        "Cycles 128",
        "先前成片",
        "本轮成片",
    ]
    xs = [36, 287, 538, 789, 1066, 1196, 1326]
    for x, t in zip(xs, titles, strict=True):
        put(x, 131, t, 18, MINT if t == "本轮成片" else SOFT, True)
    native, _, cap = canvas(1512, 1280)
    cap(23, 42, "香水   /   同一显示变换，原尺寸裁切", 33, FG, True)
    for i, t in enumerate(["Cycles 128", "原 32 档", "新成片"]):
        cap(22 + i * 498, 90, t, 22, MINT if i == 2 else FG, True)
    full, _, title = canvas(2584, 2320)
    title(16, 43, "Cycles 128   /   左", 29, FG, True)
    title(1304, 43, "NeoBlender   /   右", 29, MINT, True)
    tmp = Path("target/single/view146.rgba")
    for j, s in enumerate(SEEDS):
        p = root / "round128"
        old = p / SCENE / f"refT32_{s}/linear.f32"
        cy = p / f"cycles/{SCENE}_{s}.f32"
        new = (
            out / SCENE / f"{label}_{s}/linear.f32"
            if n != 146
            else out / SCENE / f"refR8_{j}_{s}/linear.f32"
        )
        raw = new.with_suffix(".raw") if n != 146 else old.with_suffix(".raw")
        for x, a in zip(
            xs[:4],
            [truth, image(old)[WINDOW], image(raw)[WINDOW], image(new)[WINDOW]],
            strict=True,
        ):
            panel.paste(tile(a), (x, 155 + j * 312))
        put(36, 446 + j * 312, f"种子 {s}", 17, GOLD)
        for k, path in enumerate([cy, old, new]):
            rgb = convert(exe, path, tmp, str(s))[0].convert("RGB")
            panel.paste(
                rgb.crop((725, 580, 779, 720)).resize(
                    (108, 280), Image.Resampling.NEAREST
                ),
                (xs[k + 4], 155 + j * 312),
            )
            native.paste(rgb.crop((398, 370, 882, 720)), (18 + k * 498, 115 + j * 392))
            if k != 1:
                full.paste(rgb, (8 + (k // 2) * 1288, 84 + 745 * j))
        cap(20, 484 + j * 392, f"种子 {s}", 17, GOLD)
        title(12, 815 + 745 * j, f"种子 {s}", 15, SOFT)
    panel.save(out / "base.png")
    native.save(out / "native.png")
    full.save(out / "full.png")


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    n = int(sys.argv[2])
    if n == 146:
        timing(root / "round146")
        preview(root)
    else:
        views(root, n, sys.argv[3])
