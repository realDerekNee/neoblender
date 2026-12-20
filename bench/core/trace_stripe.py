"""Texture and reflection regressions for the optional directional postprocess."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from paired_pacing import save
from physics_r2_report import FG, MINT, SOFT, canvas
from PIL import Image, ImageDraw, ImageFont
from trace_line_check import compile_rust
from trace_tangent_cpu import SEEDS, H, W, get, image, stat


def pattern():
    pic = Image.new("L", (128, 110))
    dr = ImageDraw.Draw(pic)
    dr.text(
        (9, 2),
        "R 6.3",
        font=ImageFont.truetype("/System/Library/Fonts/Hiragino Sans GB.ttc", 36),
        fill=255,
    )
    dr.line((10, 56, 118, 56), fill=255, width=1)
    dr.line((10, 70, 118, 70), fill=255, width=2)
    for x in range(10, 118, 5):
        dr.line((x, 84, x, 100), fill=255, width=1)
    return np.asarray(pic) / 255.0


def fixture():
    base = np.zeros((H, W, 3), dtype=np.float32)
    a = base.copy()
    n = base.copy()
    t = pattern()
    x = np.arange(128)
    q = (x - 64) / 68
    roi = []
    for k in range(4):
        y = 40 + k * 148
        sl = np.s_[y : y + 110, 576:704]
        roi.append(sl)
        base[sl] = (1.0 - [0.18, 0.18, 0.55, 0.08][k] * t)[:, :, None]
        n[sl] = np.stack((q, np.sqrt(1 - q * q), x * 0), axis=-1)
        a[sl] = 0.6 if k else (0.6 - 0.2 * t)[:, :, None]
    return np.stack([base, a, n]), base, roi


def filt(exe, f, c):
    p = subprocess.run(
        [exe],
        input=f.tobytes() + c.tobytes(),
        capture_output=True,
        env={**os.environ, "RAYON_NUM_THREADS": "2"},
        check=True,
    )
    a = np.frombuffer(p.stdout, dtype="<f4").reshape(H, W, 3)
    assert np.isfinite(a).all()
    return a


def score(root, exe, tag):
    d = root / "round111"
    f, c, rois = fixture()
    out = filt(exe, f, c)
    data = []
    for i, sl in enumerate(rois):
        r = out[sl][:, :, 0]
        target = c[sl][:, :, 0]
        tr = target[56, 24:104].mean()
        bar = (1.0 - r[56, 24:104].mean()) / (1.0 - tr)
        text = stat(r[6:47], target[6:47])[1]
        data.append(
            {
                "mode": tag,
                "region": i,
                "text_pct": text,
                "line_retained": bar,
                "bias": stat(r, target)[0],
            }
        )
    print(
        tag,
        "bars",
        *[round(float(r["line_retained"]), 3) for r in data],
        "text",
        *[round(float(r["text_pct"]), 3) for r in data],
    )
    np.savez_compressed(
        d / f"lines_{tag}.npz",
        target=np.stack([c[sl][:, :, 0] for sl in rois]),
        out=np.stack([out[sl][:, :, 0] for sl in rois]),
    )
    for s in SEEDS:
        z = get(s, 64, 0.095)
        neo = filt(exe, z["guide"], z["den"])
        cy = image(root / f"round105/cycles/phone_dark_{s}.f32", W, H).astype(float)
        b, r = stat(neo, cy)
        print(tag, s, round(r, 4), round(b, 4))
        data.append(
            {"mode": tag, "region": s, "text_pct": r, "line_retained": "", "bias": b}
        )
    save(d / f"lines_{tag}.csv", data)


def sheet(root, tags):
    d = root / "round111"
    width = 454 + 396 * len(tags)
    p, _, txt = canvas(width, 1570)
    txt(28, 49, "曲面高光中的文字和细纹    /    CPU 固定信号测试", 31, FG, True)
    for j, tag in enumerate(["input", *tags]):
        z = np.load(d / f"lines_{tags[0] if not j else tag}.npz")
        txt(
            22 + j * 396,
            112,
            {"input": "输入", "base": "仅沿引导方向", "guard": "增加反射边缘保护"}[tag],
            24,
            MINT if j == len(tags) else FG,
        )
        for i, v in enumerate(z["target" if j == 0 else "out"]):
            tile = Image.fromarray(
                np.clip((v - 0.65) * 650, 0, 255).astype("uint8")
            ).resize((384, 330), Image.Resampling.NEAREST)
            p.paste(tile, (22 + j * 396, 146 + i * 343))
    txt(
        22,
        1537,
        "依次是材质文字、18% 反射、55% 反射、8% 反射。统一显示范围，三倍放大。",
        21,
        SOFT,
    )
    p.save(d / "lines.png")


if __name__ == "__main__":
    root = Path(sys.argv[1])
    tag = sys.argv[2]
    assert tag in ("base", "guard")
    score(root, compile_rust("846f3ffd54c4" if tag == "base" else None), tag)
    sheet(root, ["base"] if tag == "base" else ["base", tag])
