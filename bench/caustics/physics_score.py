"""Reproduce the P5 count in linear light, including every original pixel."""

import json
import math
import sys
import zipfile

import numpy as np
from physics_run import cases, extra, results, run, seeds, variants
from PIL import Image
from scipy.ndimage import convolve, median_filter
from scipy.optimize import brentq
from score import csvfile
from sheets import gold, muted, sheet, teal, text

base = results()


def mask(img):
    m = img.mean(axis=-1)
    candidate = (m > 8 * median_filter(m, size=3)) & (m > 2 * m.mean()) & (m > 1e-4)
    return candidate & (convolve(candidate.astype(int), np.ones((3, 3), int), mode="constant") == 1)


def exact(side):
    # Unfold a mirror of height 0.9, integrate visible part of rectangle
    # against cos(receiver) cos(light) / (pi r^2). Same centre samples as r1.
    y, x = np.mgrid[:32, :64]
    x = 1 + (x + 0.5 - 32) * 2 * 36 / 40 / 64
    y = (16 - y - 0.5) * 2 * 36 / 40 / 64
    h = side / 2
    a, b = -1 - h, -np.clip(1.1 * x / 0.9, 1 - h, 1 + h)

    def f(u, v):
        u = u - x
        v = v - y
        s, t = np.hypot(2, u), np.hypot(2, v)
        return (u / s * np.arctan(v / s) + v / t * np.arctan(u / t)) / (2 * math.pi)

    return 0.8 * (0.8 / side) ** 2 * (f(b, h) - f(a, h) - f(b, -h) + f(a, -h))


def physics():
    rows = []
    for kind in ("general", "delta"):
        for device in ("cpu", "metal"):
            path = base / (kind + "-" + device)
            if not (path / "record.json").exists():
                continue
            for k, c in cases(kind).items():
                a = np.fromfile(path / (k + ".f32"), "<f4").astype(float).reshape(c["h"], c["w"], 3)
                assert np.isfinite(a).all()
                if k.startswith("match"):
                    v = a.mean()
                    target = 1
                    lim = 0.01
                elif k == "clearChannel":
                    v = abs(a.mean(axis=(0, 1)) - [1, 0, 0]).max()
                    target = 0
                    lim = 0.005
                else:
                    y = a.mean(axis=(0, 2))
                    v = np.interp(0.9, y, np.arange(len(y))) - np.interp(0.1, y, np.arange(len(y)))
                    r = 128 * 100 / 36 * 0.05 * abs(1 / 2 - 1 / int(k[-1]))
                    target = (
                        2
                        * r
                        * brentq(lambda x: (math.asin(x) + x * math.sqrt(1 - x * x)) / math.pi - 0.4, 0, 1)
                    )
                    lim = 0.75 if r else 1.5
                rows.append(
                    {
                        "kind": kind,
                        "device": device,
                        "scene": k,
                        "value": v,
                        "target": target,
                        "tolerance": lim,
                        "passed": abs(v - target) <= lim,
                    }
                )
    csvfile(base / "fixes.csv", rows)
    print("fixtures", sum(r["passed"] for r in rows), "/", len(rows))


def evaluate():
    rows = []
    tiles = {}

    def assay(mode, variant, seed, a, d):
        a = a.astype(float).reshape(32, 64, 3)
        d = d.astype(float).reshape(32, 64, 3)
        assert np.isfinite(a).all() and np.isfinite(d).all() and a.min() >= 0 and d.min() >= 0
        truth = exact(variants[variant])
        residual = (a - d).mean(axis=-1)
        blocked = variant in ("blocked", "screen")
        err = 100 * residual.mean() / truth.mean() - (0 if blocked else 100)
        # With blockers, report leakage as a percentage of the unblocked analytic reflected energy.
        r = {
            "path": mode,
            "case": variant,
            "seed": seed,
            "isolated": int(mask(a).sum()),
            "direct_isolated": int(mask(d).sum()),
            "max": a.max(),
            "median": np.median(a),
            "reflected": residual.mean(),
            "theory": 0 if blocked else truth.mean(),
            "error_pct": err,
            "mae": np.abs(residual - (0 if blocked else truth)).mean(),
            "passed": not mask(a).any() and not mask(d).any() and abs(err) <= 5,
        }
        rows.append(r)
        tiles[mode, variant, seed] = (residual, r)

    original = run.out.parent / "physics-audit/r1/evidence.zip"
    if original.is_file():
        with zipfile.ZipFile(original) as z:
            prefix = ".audit/needleSharp/renderer-caustics/"
            assert json.loads(z.read(prefix + "inputs.json"))["cases"] == json.loads(json.dumps(cases("off")))
            for seed in seeds:
                assay(
                    "audit",
                    "tiny",
                    seed,
                    *[
                        np.frombuffer(z.read(prefix + f"tiny{k}_{seed}.f32"), "<f4")
                        for k in ("bounce", "direct")
                    ],
                )
        assert sum(r["isolated"] for r in rows) == 22
    for label in ("off", "on"):
        path = base / (label + "-metal")
        if not (path / "record.json").exists():
            continue
        for variant in variants if label == "on" else ["tiny"]:
            for seed in seeds + (extra if label == "on" and variant == "tiny" else []):
                assay(
                    label,
                    variant,
                    seed,
                    *[np.fromfile(path / f"{variant}{k}_{seed}.f32", "<f4") for k in ("bounce", "direct")],
                )
    csvfile(base / "reflection.csv", rows)
    for label in ("audit", "off", "on"):
        for variant in variants:
            rs = [r for r in rows if r["path"] == label and r["case"] == variant]
            if rs:
                print(
                    label,
                    variant,
                    len(rs),
                    sum(r["isolated"] for r in rs),
                    [round(r["error_pct"], 3) for r in rs],
                    max(r["max"] for r in rs),
                )
    if not all((m, "tiny", seeds[0]) in tiles for m in ("off", "on")):
        return
    board, draw = sheet(1396, 1030)
    text(draw, (32, 18), "小面光源   /   有限镜面反射", 30, bold=True)
    text(
        draw,
        (32, 72),
        "64 × 32   ·   128 spp   ·   无降噪、钳制或光泽过滤   ·   反射帧减直接帧，线性亮度共用显示范围",
        18,
        muted,
    )
    for i, title in enumerate(("原锐利路径", "灯端取样", "解析积分")):
        text(draw, (32 + 452 * i, 120), title, 21, [gold, teal, muted][i], True)
    for j, seed in enumerate(seeds):
        for i, key in enumerate(("off", "on", "exact")):
            if key == "exact":
                m = exact(0.04)
                sub = f"种子 {seed}    ·    像素中心积分"
            else:
                m, r = tiles[key, "tiny", seed]
                sub = f"种子 {seed}    ·    {r['isolated']} 亮点    ·    能量 {r['error_pct']:+.2f}%"
            tile = Image.fromarray(np.clip(m / 0.03 * 255, 0, 255).astype("uint8")).convert("RGB")
            board.paste(tile.resize((416, 208), Image.Resampling.NEAREST), (32 + 452 * i, 165 + 264 * j))
            text(draw, (32 + 452 * i, 382 + 264 * j), sub, 17, muted)
    text(
        draw,
        (32, 959),
        "显示白点 0.03，超出部分截白。统计使用未裁剪的浮点帧，亮点在扣除直接光之前计数。",
        17,
        muted,
    )
    board.save(base / "reflection.png")


if __name__ == "__main__":
    base = results(*sys.argv[1:])
    physics()
    evaluate()
