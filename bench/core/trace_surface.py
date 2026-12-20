"""Isolate localized dips on a common support, without per-render normalization."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from paired_pacing import save
from physics_r2_report import FG, GOLD, MINT, SOFT, canvas, read
from PIL import Image
from product_linear import image
from product_metal import digest
from trace_agx_check import build
from trace_agx_sheet import convert
from trace_halo import LENS, SEEDS
from trace_plate import diagnostic, plate, smooth


def swatch(r, mask):
    low = np.array([254, 162, 60])
    mid = np.array([47, 64, 85])
    high = np.array([71, 224, 201])
    u = np.clip(r[:, :, None] / 0.025, -1, 1)
    pixels = mid + np.maximum(u, 0) * (high - mid) - np.minimum(u, 0) * (low - mid)
    pixels[~mask] = [22, 34, 47]
    return Image.fromarray(np.rint(pixels[18:154, 23:149]).astype("uint8")).resize(
        (252, 272), Image.Resampling.NEAREST
    )


def main(root, number=112):
    assert number in (112, 115)
    d = root / f"round{number}"
    earlier = 105 if number == 112 else 115
    latest = "ref64e095" if number == 112 else "ref80e085"
    keys = ((earlier, "refTrim"), (number, latest))
    refs = {s: d / f"cycles/phone_dark_{s}.f32" for s in SEEDS}
    cy = {s: image(p, 1280, 720)[LENS] for s, p in refs.items()}
    m = plate(np.mean(list(cy.values()), axis=0))
    panel, draw, txt = canvas(1664, 1010)
    txt(40, 52, "镜头之间的黑点   /   种子 18427", 35, FG, True)
    txt(1624, 52, "固定位置放大 8 倍    ·    同一 AgX 显示转换", 23, SOFT, anchor="rm")
    txt(40, 553, "台面相对同种子 Cycles 的线性亮度偏差", 28, FG, True)
    txt(
        1624,
        553,
        "每组左为原方案，右为本轮    ·    三组使用同一遮罩",
        22,
        SOFT,
        anchor="rm",
    )
    title = (
        "Cycles Metal    128 上限",
        f"第 {earlier} 轮    refTrim",
        f"第 {number} 轮    {latest}",
    )
    rows = []
    exe = build(True)
    with TemporaryDirectory(dir=exe.parent) as tmp:
        out = Path(tmp) / "rgb"
        for j, s in enumerate(SEEDS):
            x = 40 + j * 536
            txt(x, 613, f"种子 {s}", 23, FG, True)
            paths = [refs[s]]
            for k, (n, mode) in enumerate(keys):
                source = root / f"round{n}"
                path = source / f"phone_dark/{mode}_{s}/linear.f32"
                row = next(
                    r
                    for r in read(source / "seed.csv")
                    if r["mode"] == mode and int(r["seed"]) == s
                )
                assert digest(path) == row["hash"]
                paths.append(path)
                a = image(path, 1280, 720)[LENS]
                g = diagnostic(a, cy[s], m, s, mode)
                r = smooth(a.mean(-1).astype(float) - cy[s].mean(-1).astype(float), 1)
                points = np.argwhere(m & (r < -0.025))
                assert len(points) == g["dip_count"]
                g["coordinates_xy"] = " ".join(
                    f"{u + LENS[1].start}/{v + LENS[0].start}" for v, u in points
                )
                rows.append(g)
                panel.paste(swatch(r, m), (x + k * 260, 646))
                txt(
                    x + 314 + 118 * k,
                    613,
                    f"{len(points)} 处",
                    23,
                    GOLD if not k else MINT,
                    True,
                )
            if s == 18427:
                for k, path in enumerate(paths):
                    im, _ = convert(exe, path, out, str(s))
                    tile = im.crop((534, 146, 598, 190)).resize(
                        (512, 352), Image.Resampling.NEAREST
                    )
                    left = 40 + k * 536
                    panel.paste(tile, (left, 140))
                    txt(left, 108, title[k], 24, MINT if k == 2 else FG, True)
    txt(
        40,
        962,
        "取 3×3 均值，橙色表示偏暗，绿色表示偏亮。色阶在 ±0.025 截止，计数只含低于 −0.025 的位置。",
        22,
        SOFT,
    )
    for i in range(211):
        t = 0.025 * (i / 105 - 1)
        col = np.array([47, 64, 85]) + abs(t) / 0.025 * (
            np.array([254, 162, 60] if t < 0 else [71, 224, 201])
            - np.array([47, 64, 85])
        )
        draw.line((1400 + i, 950, 1400 + i, 974), tuple(np.rint(col).astype(int)))
    panel.save(d / "zoom.png")
    save(d / "before.csv", rows)
    print(
        m.sum(),
        [
            (g["seed"], g["mode"], g["dip_count"], round(g["patch_pct"], 2))
            for g in rows
        ],
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 112)
