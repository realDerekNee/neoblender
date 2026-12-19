"""Metal self-intersection diagnostics. See README for the optional studio reproduction."""

import math
import sys
from pathlib import Path

import numpy as np
from run import baseline, bins, job, root
from scipy.ndimage import uniform_filter
from score import csvout, pixels, quality, records, sheet

folder = root / "round5"
exe = bins / "gpu_bench"


def render(label, binary, scene, size, spp, mode, *opts, runs=4):
    if (folder / (label + ".jsonl")).exists():
        return
    job(
        "round5",
        label,
        "SEED=42",
        "DENOISE=0",
        "NB_ADAPTIVE=0",
        f"NB_RENDER_CORE={mode}",
        *opts,
        binary,
        "still",
        scene,
        *size,
        spp,
        runs,
        "@/" + label,
    )


def flat():
    for mode, name in enumerate(("off", "core")):
        for wf in (0, 1):
            for suffix in ["", "_m"]:
                render(
                    f"plane_{name}_{wf}{suffix}",
                    exe,
                    f"bench/core/precision{suffix}.nb",
                    (640, 360),
                    16,
                    mode,
                    f"NB_WAVEFRONT={wf}",
                )


def contact():
    for case in sorted(Path("bench/contact").glob("*.nb")):
        for mode, name in enumerate(("base", "core")):
            render(f"{case.stem}_{name}", exe if mode else baseline, case, (480, 360), 64, mode, runs=2)


def studio(binary, scene):
    # Use exactly the same DSL/kernel build for CPU and both Metal measurements.
    for mode, name in enumerate(("base", "core")):
        render("product_" + name, binary, scene, (960, 540), 128, mode, runs=4)
    render("product_cpu", binary, scene, (960, 540), 128, 0, "BENCH_DEVICE=cpu", runs=1)


def read(tag):
    (r,) = records(folder / (tag + ".jsonl"))
    assert r["device"] == ("cpu" if tag == "product_cpu" else "metal") and not r["denoise"]
    return r


def compare():
    results = []
    trays = []
    for wf, name in enumerate(["主内核", "Wavefront"]):
        tiles = []
        for mode, label in [("off", "修复前"), ("core", "修复后")]:
            scene = f"plane_{mode}_{wf}"
            mm, metres = read(scene), read(scene + "_m")
            if not tiles:
                tiles.append((metres["png"], f"{name}    /    米制参考"))
            db, ssim = quality(mm["png"], metres["png"])
            err = (pixels(mm["png"]) - pixels(metres["png"])) * 255
            mae = float(np.mean(np.abs(err)))
            results.append(
                {
                    "scene": scene,
                    "mm_ms": round(mm["warm_ms"], 3),
                    "metre_ms": round(metres["warm_ms"], 3),
                    "db": db,
                    "ssim": ssim,
                    "mae_255": round(mae, 6),
                    "max_255": int(np.abs(err).max().round()),
                    "bias_255": round(float(err.mean()), 6),
                }
            )
            tiles.append((mm["png"], f"毫米 · {label}    /    平均绝对差 {mae:.4f} 级"))
        trays.append(tiles)
    csvout(folder / "plane.csv", results)
    sheet(folder / "plane.png", "同一平面和太阳光    /    坐标等比放大 1000 倍，16 spp 无降噪", trays)

    results = []
    for path in sorted(Path("bench/contact").glob("*.nb")):
        a, b = [read(f"{path.stem}_{name}") for name in ("base", "core")]
        delta = np.abs(pixels(a["png"]) - pixels(b["png"])) * 255
        db, ssim = quality(a["png"], b["png"])
        results.append(
            {
                "scene": path.stem,
                "base_ms": round(a["warm_ms"], 3),
                "core_ms": round(b["warm_ms"], 3),
                "pixels_changed": int((delta.max(axis=2) > 0).sum()),
                "max_255": round(float(delta.max())),
                "db": db,
                "ssim": ssim,
            }
        )
    csvout(folder / "contact.csv", results)
    if not (folder / "product_cpu.jsonl").exists():
        return
    ref = read("product_cpu")["png"]
    results = []
    tiles = []
    for name, label in [("base", "原版路径"), ("core", "内核修复")]:
        r = read("product_" + name)
        db, ssim = quality(r["png"], ref)
        d = (pixels(r["png"]) - pixels(ref)) * 255
        # Stay clear of the product, the shadow and image boundaries.
        roi = np.zeros(d.shape[:2], bool)
        roi[60:500, 40:300] = True
        roi[60:500, 700:920] = True
        box = uniform_filter(d, (15, 15, 1))[roi]
        rms = math.sqrt(np.mean(box**2))
        results.append(
            {
                "method": name,
                "ms": round(r["warm_ms"], 3),
                "psnr": db,
                "ssim": ssim,
                "floor_mae_255": round(float(np.abs(d[roi]).mean()), 5),
                "floor_bias_255": round(float(d[roi].mean()), 5),
                "block_rmse_255": round(rms, 5),
            }
        )
        tiles.append((r["png"], f"Metal {label}    /    地面局部均值 RMSE {rms:.2f} 级"))
    tiles.append((ref, "CPU 独立路径    /    128 spp"))
    csvout(folder / "product.csv", results)
    sheet(folder / "product.png", "毫米产品场景    /    128 spp 原图，关闭自适应和降噪", [tiles])


if __name__ == "__main__":
    if sys.argv[2] == "flat":
        flat()
        contact()
    elif sys.argv[2] == "studio":
        studio(*sys.argv[3:])
    elif sys.argv[2] == "score":
        compare()
    else:
        raise ValueError(sys.argv[2])
