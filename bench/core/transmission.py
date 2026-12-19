"""Convergence, fixed sampling and quality tests for the two dielectric scenes."""

import math
import statistics
import sys
from pathlib import Path

import numpy as np
from phase2 import bins, fixtures, job, old, root, still
from scipy.ndimage import uniform_filter
from score import csvout, pixels, quality, records, sheet

stage = "round9"
out = root / stage
# Identical camera and feature masks to round 3.
regions = {"glass": (30, 150, 265, 267), "caustics": (60, 238, 207, 325)}


def pack():
    rows = []
    for scene in regions:
        for w, h in [(317, 179), (640, 360)]:
            files = []
            times = []
            for enabled in [0, 1]:
                key = f"{scene}_{w}_pack{enabled}"
                job(
                    stage,
                    key,
                    "NB_RENDER_CORE=1",
                    f"NB_CORE_PACK={enabled}",
                    "DENOISE=0",
                    "NB_DEBUG=1",
                    "NB_ADAPTIVE=0.04",
                    "NB_ADAPTIVE_MIN=16",
                    f"NB_DUMP_AOV=@/{key}",
                    bins / "gpu_bench",
                    "still",
                    fixtures[scene],
                    w,
                    h,
                    192,
                    2,
                    "@/" + key,
                )
                files.append(out / (key + ".aov"))
                times.append(records(out / (key + ".jsonl"))[0]["trace_ms"])
            a, b = [np.fromfile(f, dtype="<f4", offset=8) for f in files]
            assert len(a) == w * h * 9 and len(a) == len(b)
            assert np.isfinite(a).all() and np.isfinite(b).all()
            rows.append(
                {
                    "scene": scene,
                    "width": w,
                    "height": h,
                    "spp": 192,
                    "values": len(a),
                    "mismatches": np.count_nonzero(a.view("<u4") != b.view("<u4")),
                    "max_abs": float(np.max(np.abs(a - b))),
                    "dense_ms": round(times[0], 3),
                    "packed_ms": round(times[1], 3),
                }
            )
            csvout(out / "packing.csv", rows)


def sparse():
    """Separate paired timing from debug-only AOV validation."""
    rows = []
    for i, seed in enumerate([42, 117, 909]):
        for j, scene in enumerate(regions):
            for w, h in [(317, 179), (640, 360)]:
                data = {}
                for enabled in [0, 1][:: 1 if (i + j) % 2 == 0 else -1]:
                    tag = f"sparse_{scene}_{w}_{seed}_{enabled}"
                    job(
                        stage,
                        tag,
                        "NB_RENDER_CORE=1",
                        f"NB_CORE_PACK={enabled}",
                        "DENOISE=0",
                        "NB_ADAPTIVE=0.04",
                        "NB_ADAPTIVE_MIN=16",
                        f"SEED={seed}",
                        bins / "gpu_bench",
                        "still",
                        fixtures[scene],
                        w,
                        h,
                        192,
                        4,
                        "@/" + tag,
                    )
                    data[enabled] = records(out / (tag + ".jsonl"))[0]
                a, b = data[0], data[1]
                assert np.array_equal(pixels(a["png"]), pixels(b["png"]))
                rows.append(
                    {
                        "scene": scene,
                        "width": w,
                        "height": h,
                        "seed": seed,
                        "spp": 192,
                        "dense_ms": round(a["trace_ms"], 3),
                        "packed_ms": round(b["trace_ms"], 3),
                        "speedup": round(a["trace_ms"] / b["trace_ms"], 4),
                        "changed_pixels": 0,
                    }
                )
                csvout(out / "sparse.csv", rows)


def probe():
    for scene in regions:
        for label, flags in [
            ("wf", ["NB_ADAPTIVE=0"]),
            ("mega", ["NB_ADAPTIVE=0", "NB_WAVEFRONT=0"]),
            ("dense", ["NB_ADAPTIVE=0.01", "NB_CORE_PACK=0"]),
            ("packed", ["NB_ADAPTIVE=0.01"]),
            ("t2", ["NB_ADAPTIVE=0.02"]),
            ("t4", ["NB_ADAPTIVE=0.04"]),
        ]:
            still(stage, f"{scene}_{label}", bins, scene, "128,256", 3, *flags)


def final():
    for k, seed in enumerate([42, 117, 909]):
        for i, scene in enumerate(regions):
            variants = [("before", old), ("current", bins)]
            for v, exe in variants[:: 1 if (i + k) % 2 == 0 else -1]:
                still(stage, f"{scene}_{v}_{seed}", exe, scene, "128,256", 4, f"SEED={seed}")


def score(experiment):
    rows = []
    pictures = []
    for scene, (x0, y0, x1, y1) in regions.items():
        ref = Path(records(root / "round3" / (scene + "_ref.jsonl"))[0]["png"])
        rgb = pixels(ref)
        hp = rgb - uniform_filter(rgb, (3, 3, 1))
        grad = np.sqrt(np.mean(hp**2, axis=2))
        edges = grad >= np.quantile(grad, 0.9)
        tiles = {}
        samples = (
            [("wf", 42), ("mega", 42), ("dense", 42), ("packed", 42), ("t2", 42), ("t4", 42)]
            if experiment
            else [(label, seed) for seed in [42, 117, 909] for label in ["before", "current"]]
        )
        for label, seed in samples:
            tag = f"{scene}_{label}" if experiment else f"{scene}_{label}_{seed}"
            path = out / (tag + ".jsonl")
            if not path.exists() and experiment:
                continue
            for r in records(path):
                assert r["device"] == "metal"
                psnr, ssim = quality(r["png"], ref)
                img = pixels(r["png"])
                delta = img - rgb
                roi = delta[y0:y1, x0:x1]
                high = img - uniform_filter(img, (3, 3, 1))

                def db(d):
                    return round(-10 * math.log10(max(np.mean(d**2), 1e-16)), 4)

                row = {
                    "scene": scene,
                    "variant": label,
                    "seed": seed,
                    "spp": r["spp"],
                    "first_ms": round(r["first_ms"], 3),
                    "ms": round(r["warm_ms"], 3),
                    "trace_ms": round(r["trace_ms"], 3),
                    "denoise_ms": round(r["denoise_ms"], 3),
                    "filter": r["denoiser"],
                    "psnr": psnr,
                    "ssim": ssim,
                    "roi_db": db(roi),
                    "edge_db": db(delta[edges]),
                    "roi_bias_255": round(np.mean(roi) * 255, 4),
                    "detail": round(np.sum(high[edges] * hp[edges]) / np.sum(hp[edges] ** 2), 5),
                }
                rows.append(row)
                if seed == 42 and r["spp"] == 256:
                    tiles[label] = (r["png"], row)
        if experiment:
            continue
        picture = []
        for label, title in [("before", "上一版"), ("current", "新版")]:
            image, entry = tiles[label]
            picture.append((image, f"{title}   256 spp   ·   {entry['ms']:.0f} ms   ·   {entry['psnr']:.2f} dB"))
        picture.append((ref, "参考   4096 spp"))
        pictures.append(picture)
    csvout(out / ("probe.csv" if experiment else "measurements.csv"), rows)
    if experiment:
        return
    summary = []
    for scene in regions:
        for spp in [128, 256]:

            def values(label, scene=scene, spp=spp):
                data = [r for r in rows if r["scene"] == scene and r["spp"] == spp and r["variant"] == label]
                assert len(data) == 3
                return {
                    k: statistics.median(r[k] for r in data)
                    for k in (
                        "first_ms",
                        "ms",
                        "trace_ms",
                        "denoise_ms",
                        "psnr",
                        "ssim",
                        "edge_db",
                        "roi_db",
                        "detail",
                    )
                }

            a, b = values("before"), values("current")
            summary.append(
                {
                    "scene": scene,
                    "spp": spp,
                    "speedup": round(a["ms"] / b["ms"], 3),
                    **{label + "_" + k: v for label, d in [("before", a), ("current", b)] for k, v in d.items()},
                }
            )
    csvout(out / "speed.csv", summary)
    sheet(out / "glass.png", "折射与焦散   /   种子 42   ·   同一采样上限和高质量引导过滤", pictures)


if __name__ == "__main__":
    {
        "pack": pack,
        "sparse": sparse,
        "probe": probe,
        "final": final,
        "score_probe": lambda: score(True),
        "score": lambda: score(False),
    }[sys.argv[2]]()
