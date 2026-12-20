"""Show where the capped pilot would spend work, and the 3 saved-input DC checks."""

import sys
from pathlib import Path

import numpy as np
from physics_r2_report import FG, GOLD, MINT, SOFT, canvas, read
from PIL import Image
from product_linear import tile
from trace_flux import refs, replay
from trace_glass_gain import tapes
from trace_sparse_cpu import WINDOW
from trace_walk_cpu import SEEDS, WORK
from trace_walk_screen import guarded


def sheet(root):
    d = root / "round127"
    s = 7937
    panel, draw, txt = canvas(1632, 1136)
    txt(34, 52, "玻璃    /    把补采留给瓶身与混合边界", 35, FG, True)
    txt(1598, 52, "CPU 预测    ·    7937", 23, SOFT, anchor="rm")
    full = dict(guarded(s))
    cols = ["#162330", "#244264", "#317990", "#49bfa6", "#e0c779", "#e78562", "#fa526c"]
    labels = [8, 16, 32, 48, 64, 80, 96]
    hold = read(d / "guarded.csv")
    for i, (key, caption) in enumerate(
        [
            ("old", "原分配"),
            ("floor32-48", "倒影上限 48"),
            ("floor32-32", "倒影上限 32"),
            ("floor32-16", "倒影上限 16"),
        ]
    ):
        x = 40 + i * 400
        k = full[key]
        row = [v for v in hold if v["case"] == key]
        worst = max(float(v["worst_linear_pct"]) for v in row)
        heat = np.zeros((*k.shape, 3), np.uint8)
        for col, v in zip(cols, labels, strict=True):
            heat[k == v] = list(bytes.fromhex(col[1:]))
        txt(x, 124, caption, 25, FG, True)
        panel.paste(Image.fromarray(heat), (x, 157))
        txt(x, 917, f"区域补采    {(k - 8).sum() / 1e6:.2f} 百万条", 21, FG)
        txt(x, 962, f"交叉最差    {worst:.3f}%", 21, MINT if worst <= 6 else GOLD, True)
    for i, (col, v) in enumerate(zip(cols, labels, strict=True)):
        x = 44 + i * 209
        draw.rectangle((x, 1014, x + 26, 1040), fill=col)
        txt(x + 39, 1026, str(v) + " spp", 22, FG)
    txt(
        40,
        1092,
        "352 × 720 像素区域。补采量从第 8 样本后统计。全幅误差用三颗种子与三张 Cycles 128 档计时图逐对比较。",
        21,
        SOFT,
    )
    panel.save(d / "allocation.png")
    target = refs(root).mean(0)
    panel, _, txt = canvas(1660, 1240)
    txt(30, 52, "暗区重建    /    固定第 109 轮原始输入", 36, FG, True)
    txt(1630, 52, "只重放滤波    ·    局部统一提亮 6 倍", 22, SOFT, anchor="rm")
    for i, title in enumerate(
        ["未滤波输入", "原网格 16 / 8", "小网格 12 / 6", "Cycles 8192 均值"]
    ):
        txt(169 + i * 375, 130, title, 22, MINT if i == 2 else FG, True)
    store = {"reference": target}
    for j, (name, s, t) in enumerate(tapes(root)):
        if name != "mask":
            break
        assert s in SEEDS
        y = 170 + 346 * j
        vals = (
            [t[0][WINDOW]]
            + [
                replay(WORK.parent / path, *t)[1][-1][WINDOW]
                for path in ("offline_flux", "gain_fine12")
            ]
            + [target]
        )
        txt(32, y + 123, str(s), 24, FG, True)
        for i, p in enumerate(vals):
            if i < 3:
                store[f"p{s}_{i}"] = p
            x = 169 + i * 375
            panel.paste(tile(p * 6, 236, 276), (x, y))
            txt(
                x,
                y + 307,
                f"{100 * (p.mean(dtype=float) / target.mean() - 1):+.2f}%",
                22,
                MINT if i == 2 else FG,
            )
    txt(
        31,
        1204,
        "底部数字是相对三张独立 8192 spp 暗区均值的偏差。两档使用相同原图、法线与 OIDN 输出。",
        21,
        SOFT,
    )
    panel.save(d / "gain.png")
    np.savez_compressed(d / "saved.npz", **store)


if __name__ == "__main__":
    sheet(Path(sys.argv[1]))
