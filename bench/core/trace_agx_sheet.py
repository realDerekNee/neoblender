"""Offline 1:1 product sheet, applying the measured Studio view to both HDRs.

Supply the local round directory root. No exposure matching, retouch or resize.
"""

import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from paired_pacing import save
from physics_r2_report import FG, MINT, SOFT, canvas, read
from PIL import Image
from trace_agx_check import build


def convert(exe, src, dst, seed):
    result = subprocess.run(
        [exe, src],
        text=True,
        capture_output=True,
        check=True,
        env={
            **os.environ,
            "NB_OFFLINE_RGBA": str(dst),
            "NB_OFFLINE_SEED": seed,
            "RAYON_NUM_THREADS": "2",
        },
    )
    dark, changed = map(int, result.stdout.split())
    assert changed == 0, (src, changed)
    return Image.frombytes("RGBA", (1280, 720), dst.read_bytes()), dark


def sheet(root):
    exe = build(studio=True)
    rows = []
    pic, _, txt = canvas(2624, 1680)
    txt(24, 46, "同一 AgX 与镜头暗角    /    原尺寸 1280 × 720", 36, FG, True)
    txt(
        2600,
        46,
        "曝光 0    ·    暗角 0.1    ·    原始线性成片统一转换",
        25,
        SOFT,
        False,
        "rm",
    )
    with TemporaryDirectory(dir=exe.parent) as tmp:
        rgba = Path(tmp) / "verify.rgba"
        for n, y, mode, scene, desc in [
            (105, 128, "refTrim", "phone_dark", "手机"),
            (99, 916, "ref48", "perfume_glass", "香水"),
        ]:
            d = root / f"round{n}"
            best = next(r for r in read(d / "speed.csv") if r["mode"] == mode)
            for r in read(d / "seed.csv"):
                seed = r["seed"]
                folder = d / scene / f"{r['mode']}_{seed}"
                neo, count = convert(exe, folder / "linear.f32", rgba, seed)
                (png,) = folder.glob("*spp.png")
                with Image.open(png) as prod:
                    mismatch = int(
                        np.count_nonzero(
                            np.asarray(prod.convert("RGBA")) != np.asarray(neo)
                        )
                    )
                rows.append(
                    {
                        "round": n,
                        "mode": r["mode"],
                        "seed": seed,
                        "black": count,
                        "agx_changed": 0,
                        "png_mismatch": mismatch,
                    }
                )
                assert not mismatch, (folder, mismatch)
                if r["mode"] != mode or seed != best["seed"]:
                    continue
                cy, _ = convert(exe, d / f"cycles/{scene}_{seed}.f32", rgba, seed)
                txt(
                    24,
                    y - 30,
                    f"{desc}    /    Cycles Metal    ·    128 上限    ·    种子 {seed}",
                    26,
                    SOFT,
                    True,
                )
                txt(
                    1320,
                    y - 30,
                    f"NeoBlender    /    {mode}    ·    {best['spp']} 上限    ·    种子 {seed}",
                    26,
                    MINT,
                    True,
                )
                pic.paste(cy, (24, y))
                pic.paste(neo, (1320, y))
    assert (
        len(rows) == 12
        and sum(r["seed"] == "18427" and r["mode"] == "refTrim" for r in rows) == 1
    )
    save(root / "round105/agx_verify.csv", rows)
    pic.save(root / "round105/native.png")


if __name__ == "__main__":
    sheet(Path(sys.argv[1]))
