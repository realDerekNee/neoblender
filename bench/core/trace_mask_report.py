"""Compare a frozen dark reflection with all three independent 8192-spp EXRs."""

import re
import sys
from pathlib import Path

import numpy as np
from paired_pacing import save
from physics_r2_report import FG, GOLD, MINT, SOFT, canvas
from product_linear import image, tile
from trace_amber_reference import IDS
from trace_closeup import stat
from trace_flux import measure, probe, refs
from trace_refill import SC, SEEDS
from trace_sparse_cpu import WINDOW


def inspect(root, n, mode="refMask"):
    dest = root / f"round{n}"
    cpu = n == 108
    target = refs(root)
    mean = target.mean(0)
    chart, _, text = canvas(1480, 1200)
    text(34, 47, "香水   /   瓶底暗区的线性亮度", 36, FG, True)
    text(1446, 47, "局部 CPU 回放" if cpu else "完整 Metal 成片", 25, MINT, True, "rm")
    for i, s in enumerate(
        ("第 99 轮成片", "补采后原始图", "补采后成片", "Cycles 8192 三张均值")
    ):
        text(155 + i * 328, 117, s, 23, MINT if i == 2 else FG, True)
    rows = []
    cmds = []
    result = []
    if not cpu:
        exe = probe(compact=n >= 128)
    for i, s in enumerate(SEEDS):
        orig = image(root / f"round99/{SC}/ref48_{s}/linear.f32", 1280, 720)[WINDOW]
        if cpu:
            p = np.load(dest / f"{s}-masked.npz")
            raw, out = p["raw"], p["out"]
        else:
            job = dest / SC / f"{mode}_{s}"
            a, b, c = [
                image(job / f"linear.{ext}", 1280, 720)
                for ext in ("raw", "oidn", "f32")
            ]
            nr = np.fromfile(job / "linear.normal", "<f4").reshape(720, 1280, 3)
            assert np.isfinite(nr).all()
            cy = image(dest / f"cycles/{SC}_{s}.f32", 1280, 720)
            rows += measure(exe, dest, s, 8, a, nr, b, c, cy, target, True)
            raw, out = a[WINDOW], c[WINDOW]
            for k, frame in enumerate(
                (job / "gpu.log").read_text().split("hb: metal wf")[1:]
            ):
                tag = re.search(r"masked glass 16=(\d+) 32=(\d+) 64=(\d+)", frame)
                cap = re.search(
                    r"glass refill tiles=(\d+) max_paths=(\d+) max_ms=([\d.]+) stop_ms=12",
                    frame,
                )
                cmds.append(
                    {
                        "seed": s,
                        "run": k,
                        "low": tag[1],
                        "mid": tag[2],
                        "high": tag[3],
                        "commands": cap[1],
                        "paths": cap[2],
                        "max_ms": cap[3],
                    }
                )
        top = 147 + 327 * i
        text(32, top + 110, str(s), 26, FG, True)
        text(32, top + 155, "成片 / 原始", 18, SOFT)
        delta = stat(out.astype(float), raw.astype(float))[0]
        text(32, top + 186, f"{delta:+.2f}%", 21, MINT if abs(delta) <= 2 else GOLD)
        for col, film in enumerate([orig, raw, out, mean]):
            left = 155 + col * 328
            chart.paste(tile(film * 6, 236, 276), (left, top))
            e = stat(film, mean)[0]
            text(
                left,
                top + 298,
                f"{film.mean():.5f}    {e:+.2f}%"
                if col < 3
                else f"{film.mean():.5f}    参考",
                21,
                SOFT if col == 3 else MINT if abs(e) <= 2 else GOLD,
            )
        result.append(
            {
                "seed": s,
                "old_pct": stat(orig.astype(float), mean)[0],
                "raw_pct": stat(raw, mean)[0],
                "post_raw_pct": delta,
                "post_pct": stat(out.astype(float), mean)[0],
                **{
                    f"vs_{t}": stat(out.astype(float), ref)[0]
                    for t, ref in zip(IDS, target, strict=True)
                },
            }
        )
    text(
        32,
        1160,
        "59 × 69 裁片统一提亮 6 倍后映射显示。列下数字是未提亮的线性 RGB 均值及对 8192 参考均值的偏差。",
        21,
        SOFT,
    )
    chart.save(dest / "compare.png")
    save(dest / "cross.csv", result)
    if not cpu:
        save(dest / "flux.csv", rows)
        save(dest / "commands.csv", cmds)
        crops = {f"cycles_{s}": r for s, r in zip(IDS, target, strict=True)}
        for s in SEEDS:
            z = np.load(dest / f"crop_{s}_8.npz")
            for key in z.files:
                crops[f"stage_{s}_{key}"] = z[key]
            for key in ["raw", "f32"]:
                crops[f"metal_{s}_{key}"] = image(
                    dest / SC / f"{mode}_{s}/linear.{key}", 1280, 720
                )[WINDOW]
        np.savez_compressed(dest / "crops.npz", **crops)
    for r in result:
        print(*[round(float(v), 4) for v in r.values()])


if __name__ == "__main__":
    inspect(Path(sys.argv[1]), int(sys.argv[2]), *sys.argv[3:])
