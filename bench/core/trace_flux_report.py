"""Compare raw and postprocess means, re-synthesizing each recorded intermediate."""

import re
import sys
from pathlib import Path

import numpy as np
from paired_pacing import save
from physics_r2_report import FG, GOLD, MINT, SOFT, canvas, read
from PIL import Image
from product_linear import image, load, tile
from trace_flux import measure, probe, refs
from trace_sparse import SC, SEEDS


def report(root, version):
    d = root / f"round{version}"
    assert version in (98, 99)
    target = refs(root)
    if version == 99:
        assert 0 < load(d / "lease.json")["seconds"] < 360
        exe = probe()
        rows = []
        trace = []
        for s in SEEDS:
            job = d / SC / f"ref48_{s}"
            # Signed geometric normals have no positive-mean constraint.
            n = np.fromfile(job / "linear.normal", "<f4").reshape(720, 1280, 3)
            assert np.isfinite(n).all()
            raw, net, final = [
                image(job / f"linear.{ext}", 1280, 720)
                for ext in ("raw", "oidn", "f32")
            ]
            cy = image(d / f"cycles/{SC}_{s}.f32", 1280, 720)
            rows += measure(exe, d, s, 48, raw, n, net, final, cy, target, True)
            log = (job / "gpu.log").read_text()
            tiles = re.findall(
                r"glass refill tiles=(\d+) max_paths=(\d+) max_ms=([\d.]+) stop_ms=12",
                log,
            )
            flux = re.findall(r"nb: glass flux (\d+) pixels ([\d.]+) ms", log)
            assert len(tiles) == len(flux) == 4
            for i, ((nt, npth, ms), (changed, m)) in enumerate(
                zip(tiles, flux, strict=True)
            ):
                assert int(npth) <= 16384 and float(ms) <= 12
                trace.append(
                    {
                        "seed": s,
                        "run": i,
                        "tiles": nt,
                        "largest": npth,
                        "max_ms": ms,
                        "changed": changed,
                        "post_ms": m if i else "",
                    }
                )
        save(d / "commands.csv", trace)
        save(d / "flux.csv", rows)
        shots = [(s, 48) for s in SEEDS]
        chosen = read(d / "flux.csv")
    else:
        shots = [(233, 96), (3221, 48), (19819, 48), (37273, 96)]
        chosen = read(d / "flux.csv") + read(d / "fixed48.csv") + read(d / "blind.csv")
    w = 1670
    pic, draw, txt = canvas(w, 188 + 343 * len(shots))
    title = "单帧玻璃   /   降噪与重建前后的暗区"
    txt(36, 49, title, 36, FG, True)
    txt(
        w - 36,
        49,
        "CPU    ·    同一份原图"
        if version == 98
        else "Metal    ·    48 下限    /    96 上限",
        24,
        MINT,
        True,
        "rm",
    )
    draw.line((36, 96, w - 36, 96), fill="#344457", width=1)
    for x, t in zip(
        (36, 281, 559, 837, 1115, 1393),
        (
            "样本与均值",
            "原始 RGB",
            "仅 OIDN",
            "原重建成片",
            "校正后成片",
            "8192 × 3 参考均值",
        ),
        strict=True,
    ):
        txt(x, 133, t, 23, FG, True)
    for i, (s, first) in enumerate(shots):
        at = 169 + 343 * i
        data = np.load(d / f"crop_{s}_{first}.npz")
        stats = {
            r["stage"]: r
            for r in chosen
            if int(r["first"]) == first and int(r["seed"]) == s
        }
        before, after = stats["old"], stats["out"]
        txt(36, at + 36, f"种子 {s}", 24, FG, True)
        txt(
            36,
            at + 76,
            f"固定 {first} spp" if version == 98 else "玻璃下限 48",
            20,
            SOFT,
        )
        txt(36, at + 132, "相对原始均值", 19, SOFT)
        txt(36, at + 171, f"原先 {float(before['raw_pct']):+.2f}%", 23, GOLD)
        txt(36, at + 208, f"校正 {float(after['raw_pct']):+.2f}%", 23, MINT, True)
        txt(36, at + 254, "相对 8192 均值", 19, SOFT)
        txt(36, at + 290, f"{float(after['target_pct']):+.2f}%", 24, FG, True)
        for k, tag in enumerate(["raw", "oidn", "old", "out", "reference"]):
            a = data[tag] if tag != "reference" else target.mean(0)
            x = 281 + 278 * k
            pic.paste(
                tile(4 * a, 59, 69).resize((236, 276), Image.Resampling.NEAREST),
                (x, at),
            )
            txt(
                x,
                at + 303,
                f"{a.mean():.6f}",
                21,
                MINT if tag == "out" else SOFT,
                tag == "out",
            )
        draw.line((36, at + 327, w - 36, at + 327), fill="#344457", width=1)
    txt(
        36,
        pic.height - 18,
        "59 × 69 裁片统一提亮两档，显示前用相同色调映射。数字来自原线性 RGB，裁片未做额外平滑。",
        18,
        SOFT,
    )
    pic.save(d / "compare.png")
    if version == 99:
        pic, draw, txt = canvas(2632, 3 * 800 + 80)
        txt(32, 46, "Cycles Metal     /    128 上限", 30, FG, True)
        txt(1320, 46, "Neo Metal    /    玻璃下限 48，96 上限", 30, MINT, True)
        records = read(d / "seed.csv")
        for i, s in enumerate(SEEDS):
            info = next(r for r in records if int(r["seed"]) == s)
            y = i * 800 + 92
            for x, p in [
                (24, d / f"cycles/{SC}_{s}.f32"),
                (1328, d / SC / f"ref48_{s}/linear.f32"),
            ]:
                a = image(p, 1280, 720)
                pic.paste(tile(a, 1280, 720), (x, y))
            txt(
                24,
                y + 750,
                f"种子 {s}     ·     {float(info['cy_ms']):.2f} ms",
                24,
                SOFT,
            )
            txt(
                1328,
                y + 750,
                f"{float(info['ms']):.2f} ms     ·     能量 {float(info['bias_pct']):+.3f}%     ·     线性误差 {float(info['raw_pct']):.3f}%",
                24,
                SOFT,
            )
        pic.save(d / "perfume.png")


if __name__ == "__main__":
    report(Path(sys.argv[1]), int(sys.argv[2]))
