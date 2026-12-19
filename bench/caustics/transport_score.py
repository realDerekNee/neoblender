"""Audit transport trials against the original Cycles seed. Compare residuals before and after spatial averaging."""

import json
import re
import sys
from pathlib import Path

import numpy as np
from run import out, work
from scipy.ndimage import gaussian_filter, uniform_filter
from score import Metrics, boxes, csvfile, db, load, roi
from transport import root

glass, table = map(roi, boxes["water"])
# Covers the bright streak, both edges and the noisy exit; excludes glass silhouette.
streak = roi((354, 272, 467, 348))
ref = Metrics("water")
independent = root / "independent/water"
Y = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def blur(y):
    return gaussian_filter(y, (1.5, 1.5, 0), mode="reflect")


def score(y):
    s = ref.score(y)
    d = blur(y - ref.r)
    s.update(
        filtered=db(d * d),
        table_lp=db(d[table] ** 2),
        glass_lp=db(d[glass] ** 2),
        table_p99=round(float(np.quantile(abs(d[streak] @ Y) * 255, 0.99)), 3),
        glass_p99=round(float(np.quantile(abs(d[glass] @ Y) * 255, 0.99)), 3),
        streak=db((y[streak] - ref.r[streak]) ** 2),
        streak_lp=db(d[streak] ** 2),
    )
    # Native grain is a diagnostic only; a defocused image can have zero grain.
    high = (y - uniform_filter(y, (3, 3, 1))) @ Y
    s["grain"] = round(float(np.mean(high[streak] ** 2) ** 0.5) * 255, 3)
    return s


def linear(tag):
    path = work / ("water-transport-" + tag + ".aov")
    if path.is_file():
        return np.fromfile(path, "<f4", offset=8, count=360 * 640 * 3).reshape(360, 640, 3)
    return None


def rows():
    paths = sorted(root.glob("*/water/*.json"))
    old = out / "replica/guard-42/water/results.json"
    for path in [old, *paths] if old.is_file() else paths:
        tag = path.parent.parent.name
        if path.stem.startswith("chunk"):
            continue
        if path.stem == "combine":
            if tag != "independent":
                continue
            sample = json.loads(path.read_text())[0]
            assert sample["spp"] == 8192 and sample["seed"] == 8107
            sample.update(png=str(independent / "ref.png"))
            samples = [sample]
        else:
            samples = json.loads(path.read_text())
        log = path.with_suffix(".log") if path.stem != "results" else path.with_name("render.log")
        diagnostics = log.read_text().split("clear / flock + PID")[-1]
        assert not any(
            msg in diagnostics for msg in ("GPU Hang Error", "InnocentVictim", "Metal retry", "DISCARD")
        )
        if (
            any(r.get("flags", {}).get("NB_CAUSTICS_FUSED") for r in samples)
            and "caustic-eye: fused" not in diagnostics
        ):
            print("invalid fused fallback", path, file=sys.stderr)
            continue
        attempts = re.findall(r"caustic-map mode=([^\n]+)", diagnostics)
        if len(attempts) > 0:
            assert len(attempts) >= sum(s["runs"] for s in samples)
        for k, r in enumerate(samples):
            if r["scene"] != "water" or r.get("device") != "metal":
                raise ValueError(path)
            if (
                r.get("flags", {}).get("NB_CAUSTICS_TRANSPORT")
                and not attempts
                and "caustic-single:" not in diagnostics
            ):
                print("invalid map fallback", path, file=sys.stderr)
                continue
            y = load(r["png"])
            a = linear(tag)
            mean = ""
            if a is not None and (independent / "linear.npy").is_file():
                exact = np.load(independent / "linear.npy")
                mean = round(float((np.mean(a[streak] @ Y) / np.mean(exact[streak] @ Y) - 1) * 100), 4)
            pre = gpu = hits = attempted = solved = ""
            if attempts:
                record = "mode=" + attempts[-(len(samples) - k - 1) * r["runs"] - 1]
                meta = dict(v.split("=") for v in record.split())
                pre, gpu, hits, attempted, solved = (
                    meta.get(key, "") for key in ["pre_ms", "gpu_ms", "hits", "attempted", "solved"]
                )
            yield dict(
                tag=tag,
                spp=r["spp"],
                seed=r["seed"],
                denoiser=r.get("denoiser", "none"),
                ms=round(r.get("warm_ms") or 0, 3) or "",
                cold=round(r.get("first_ms") or 0, 3) or "",
                trace=round(r.get("trace_ms") or 0, 3) or "",
                denoise=round(r.get("denoise_ms") or 0, 3) or "",
                map_last_ms=pre,
                map_gpu_ms=gpu,
                deposits=hits,
                attempted=attempted,
                solved=solved,
                **score(y),
                streak_linear_bias_pct=mean,
                png=str(Path(r["png"]).relative_to(out)),
            )


def main():
    samples = list(rows())
    csvfile(root / "scores.csv", samples)
    comparison = next((s for s in samples if s["tag"] == "independent"), None)
    if comparison:
        # Flag numerical misses without claiming that a pass proves a visual match.
        checks = [
            "PSNR",
            "SSIM",
            "edge",
            "subject",
            "secondary",
            "filtered",
            "table_lp",
            "glass_lp",
            "streak_lp",
            "table_p99",
            "glass_p99",
        ]

        def failing(row):
            return [k for k in checks if (row[k] - comparison[k]) * (-1 if k.endswith("_p99") else 1) < 0]

        csvfile(
            root / "audit.csv",
            [
                {
                    "tag": r["tag"],
                    "spp": r["spp"],
                    "warm_ms": r["ms"],
                    "misses": ",".join(failing(r)),
                    "table_only_misses": ",".join(
                        k for k in failing(r) if k in ("table_lp", "streak_lp", "table_p99", "secondary")
                    ),
                    "png": r["png"],
                }
                for r in samples
                if r["ms"]
            ],
        )
    print(
        "tag                            spp    ms  PSNR  SSIM edge  glass table   LP gLP   tLP p99    Δ   grain  LPs"
    )
    for r in samples:
        print(
            f"{r['tag']:30s} {r['spp']:4d} {r['ms'] or 0:5.0f} "
            + " ".join(
                f"{r[key]:5.2f}"
                for key in [
                    "PSNR",
                    "SSIM",
                    "edge",
                    "subject",
                    "secondary",
                    "filtered",
                    "glass_lp",
                    "table_lp",
                    "table_p99",
                    "secondary_bias",
                    "grain",
                    "streak_lp",
                ]
            )
        )


if __name__ == "__main__":
    main()
