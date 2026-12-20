"""Measure small defects separately from full-frame errors. Offline only."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from paired_pacing import save
from physics_r2_report import FG, MINT, SOFT, canvas, read
from PIL import Image
from product_linear import image
from trace_agx_check import build
from trace_agx_sheet import convert
from trace_closeup import stat
from trace_halo import LENS, PATCH, POINT, SEEDS


def smooth(a, r):
    w = 2 * r + 1
    return np.lib.stride_tricks.sliding_window_view(np.pad(a, r, "edge"), (w, w)).mean(
        (-2, -1)
    )


def plate(ref):
    # Fixed inspection area inside the raised island, excluding all four discs
    # and its rounded corners. Reject sharp transitions on Cycles alone.
    y, x = np.indices(ref.shape[:2])
    ok = (x >= 28) & (x < 138) & (y >= 22) & (y <= 149)
    ok &= (
        np.maximum(abs(x - 83) - 24, 0) ** 2 + np.maximum(abs(y - 85) - 34, 0) ** 2
        < 31**2
    )
    for u, v, r in [(52, 55, 28), (52, 119, 28), (109, 88, 28), (110, 42, 11)]:
        ok &= (x - u) ** 2 + (y - v) ** 2 > r * r
    rg = np.lib.stride_tricks.sliding_window_view(
        np.pad(ref.mean(-1), 2, "edge"), (5, 5)
    )
    return ok & (np.ptp(rg, axis=(-1, -2)) < 0.028)


def diagnostic(c, ref, mask, seed, mode):
    x = c.mean(-1).astype(float)
    y = ref.mean(-1).astype(float)
    residual = x - y
    dip = smooth(residual, 1)[mask]
    band = (smooth(residual, 1) - smooth(residual, 6))[mask]
    p = (POINT[0] - LENS[0].start, POINT[1] - LENS[1].start)
    cut = tuple(
        slice(v.start - b.start, v.stop - b.start)
        for v, b in zip(PATCH, LENS, strict=True)
    )
    return {
        "mode": mode,
        "seed": seed,
        "pixels": mask.sum(),
        "point": x[p],
        "point_ref": y[p],
        "patch_pct": stat(c[cut], ref[cut])[0],
        "lens_pct": stat(c, ref)[1],
        "plate_pct": stat(c[mask], ref[mask])[1],
        "dip_min": dip.min(),
        "dip_1pct": np.percentile(dip, 1),
        "dip_count": (dip < -0.025).sum(),
        "band_rms": np.sqrt(np.mean(band**2)),
    }


def convert_crop(exe, td, c, s):
    p = Path(td) / "in.f32"
    full = np.zeros((720, 1280, 3), "<f4")
    full[LENS] = c
    full.tofile(p)
    return (
        convert(exe, p, Path(td) / "rgb", str(s))[0]
        .convert("RGB")
        .crop((488, 71, 664, 247))
    )


def cpu(root):
    d = root / "round106"
    exe = build(True)
    panel, _, txt = canvas(1664, 920)
    txt(24, 46, "手机    /    镜头之间的黑点从哪里来", 36, FG, True)
    txt(1640, 46, "18427   ·   CPU 路径回放   ·   统一 AgX", 22, SOFT, anchor="rm")
    rows = []
    for s in SEEDS:
        r = image(root / f"round105/cycles/phone_dark_{s}.f32", 1280, 720)[LENS]
        m = plate(r)
        pairs = [("Cycles 128", r)]
        for item in read(d / f"test-{s}.csv"):
            mode = item["mode"]
            z = np.load(d / f"{mode}-{s}.npz")
            a = z["den"]
            rows.append(diagnostic(a, r, m, s, mode))
            if mode in ("previous", "wide"):
                pairs.append(
                    (
                        "原平面判据    /    黑点处 4 样本"
                        if mode == "previous"
                        else "增加 8 像素检查    /    黑点处 16 样本",
                        a,
                    )
                )
        if s == 18427:
            with TemporaryDirectory(dir=exe.parent) as td:
                for col, (name, c) in enumerate(pairs):
                    left = 24 + 544 * col
                    txt(left, 107, name, 25, MINT if col == 2 else FG, True)
                    pic = convert_crop(exe, td, c, s)
                    panel.paste(
                        pic.resize((528, 528), Image.Resampling.NEAREST), (left, 140)
                    )
                    panel.paste(
                        pic.crop((56, 91, 100, 105)).resize(
                            (528, 168), Image.Resampling.NEAREST
                        ),
                        (left, 685),
                    )
    txt(
        24,
        886,
        "上排为 3 倍，上下两个镜头之间的窄条在下排放大至 12 倍。颜色和亮度没有按列调整。",
        21,
        SOFT,
    )
    panel.save(d / "detail.png")
    save(d / "plate.csv", rows)
    for r in rows:
        if r["mode"] in ("previous", "wide", "near"):
            print(
                r["seed"],
                r["mode"],
                *[
                    round(float(r[k]), 5)
                    for k in ("pixels", "plate_pct", "dip_min", "dip_count", "band_rms")
                ],
            )


if __name__ == "__main__":
    cpu(Path(sys.argv[1]))
