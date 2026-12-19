"""Experimental adaptive stop for rough, low-variance primary receivers."""

import statistics
import sys
from pathlib import Path

import numpy as np
from phase2 import bins, root, still
from scipy.ndimage import uniform_filter
from score import csvout, pixels, quality, records, sheet
from transmission import regions

stage = "round12"
out = root / stage
seeds = [42, 117, 909]


def compare():
    for n, seed in enumerate(seeds):
        for j, scene in enumerate(regions):
            for mode in ["default", "diffuse"][:: 1 if (n + j) % 2 == 0 else -1]:
                extra = mode == "diffuse"
                still(
                    stage,
                    f"{scene}_{mode}_{seed}",
                    bins,
                    scene,
                    "256,320" if extra else "256",
                    4,
                    f"SEED={seed}",
                    f"NB_CORE_DIFFUSE={int(extra)}",
                    "NB_ADAPTIVE=0.01",
                )


def score():
    pairs = []
    summary = []
    sheets = []
    for scene, (x, y, x1, y1) in regions.items():
        reference = Path(records(root / "round3" / (scene + "_ref.jsonl"))[0]["png"])
        ref = pixels(reference)
        detail = ref - uniform_filter(ref, (3, 3, 1))
        power = np.mean(detail**2, axis=-1)
        mask = power >= np.quantile(power, 0.9)
        row = []
        for seed in seeds:
            base = None
            for mode in ["default", "diffuse"]:
                for data in records(out / f"{scene}_{mode}_{seed}.jsonl"):
                    assert data["device"] == "metal" and data["denoiser"] == "oidn-quality-metal"
                    if mode == "default":
                        base = data
                        prior = records(root / "round9" / f"{scene}_current_{seed}.jsonl")
                        check = next(r for r in prior if r["spp"] == 256)
                        assert np.array_equal(pixels(check["png"]), pixels(data["png"])), (scene, seed)
                    spp = data["spp"]
                    image = data["png"]
                    db, ss = quality(image, reference)
                    delta = pixels(image) - ref
                    roi = delta[y:y1, x:x1]
                    edge = delta[mask]
                    vals = {
                        "scene": scene,
                        "seed": seed,
                        "variant": mode,
                        "spp": spp,
                        "ms": round(data["warm_ms"], 3),
                        "trace_ms": round(data["trace_ms"], 3),
                        "paired_speedup": round(base["warm_ms"] / data["warm_ms"], 4),
                        "psnr": db,
                        "ssim": ss,
                        "edge_db": round(-10 * np.log10(np.mean(edge**2)), 4),
                        "roi_db": round(-10 * np.log10(np.mean(roi**2)), 4),
                        "bias_255": round(255 * np.mean(roi), 5),
                    }
                    pairs.append(vals)
                    if seed == 42:
                        name = "默认" if mode == "default" else "仅放宽漫反射"
                        row.append(
                            (
                                image,
                                f"{name}   {spp} spp   ·   {vals['ms']:.0f} ms   ·   局部 {vals['roi_db']:.2f} dB",
                            )
                        )
        row.append((reference, "4096 spp   ·   独立参考图"))
        sheets.append(row)
        for mode, spp in [("default", 256), ("diffuse", 256), ("diffuse", 320)]:
            match = [r for r in pairs if r["scene"] == scene and r["variant"] == mode and r["spp"] == spp]
            assert len(match) == 3
            summary.append(
                {
                    "scene": scene,
                    "variant": mode,
                    "spp": spp,
                    **{k: statistics.median(r[k] for r in match) for k in list(vals)[4:]},
                }
            )
    csvout(out / "measurements.csv", pairs)
    csvout(out / "speed.csv", summary)
    sheet(out / "diffuse.png", "漫反射提前收敛实验   /   种子 42   ·   透射、金属、强波动像素保留原阈值", sheets)


if __name__ == "__main__":
    {"compare": compare, "score": score}[sys.argv[2]]()
