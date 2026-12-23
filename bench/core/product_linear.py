"""Report the paired product tests separately from the official R2 fixtures."""

import json
import re
import sys
from pathlib import Path
from statistics import median

import numpy as np
from physics_r2_report import FG, GOLD, MINT, PANEL, SOFT, canvas
from PIL import Image
from product_metal import config, digest, h, seeds, spp, subjects, w


def load(file):
    return json.loads(file.read_text())


def image(file, w=w, h=h):
    data = np.fromfile(file, "<f4").reshape(h, w, 3)
    assert np.isfinite(data).all() and data.mean() > 0
    return data


def tile(frame, width, height):
    positive = np.maximum(frame, 0)
    rgb = positive / (1.0 + positive)
    srgb = np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - 0.055)
    return Image.fromarray(np.rint(srgb * 255).astype(np.uint8)).resize(
        (width, height), Image.Resampling.LANCZOS
    )


def run(root):
    stage = root / "round56"
    plan = load(stage / "cycles/plan.json")
    neo = load(stage / "neo-plan.json")
    assert neo == config(root)
    assert all(plan[k] == neo[k] for k in ["cycles", "cases"])
    tool = Path(".audit/tools-r2/bench/physics").resolve()
    sys.path.insert(0, str(tool))
    import accept as a

    assert tuple(a.SEEDS) == seeds[:2]
    assert (
        plan["cycles"]["use_denoising"] and not plan["cycles"]["use_adaptive_sampling"]
    )
    cycles = load(stage / "cycles/actual.json")
    assert set(cycles) == set(plan["cases"])
    variants = ["reference", "core", "means", "slots", "fixed", "queued", "roi"]
    group = {"reference": "reference", "core": "core", "queued": "candidate"}
    labels = {
        "reference": "原路径",
        "core": "内核基线",
        "means": "材质预计算",
        "slots": "固定槽位",
        "fixed": "共享清漆计算",
        "queued": "合批降噪",
        "roi": "分区降噪",
    }
    titles = ["手机", "香水", "音箱"]
    records, rows, details = [], [], []
    for d in ["cycles", "reference", "core", "candidate", "ablations"]:
        receipt = load(stage / d / "lease.json")
        assert 0 < receipt["seconds"] < 600
        if "group" in receipt:
            assert receipt["group"] == "product_" + d
    panel, draw, text = canvas(2016, 1614)
    text(42, 58, "产品图    /    相同光传输参数与采样预算", 41, FG, True)
    text(1970, 58, "768 × 432   /   64 spp    ·    METAL", 23, MINT, True, "rm")
    text(
        42,
        122,
        "前两种子均值。统一用 x/(1+x) 压缩高光后转 sRGB。保留独立第三种子复核。底部为线性 RGB 空间误差及三种子整帧中位用时。",
        24,
        SOFT,
    )
    for j, t in enumerate(["Cycles", "原路径", "内核基线", "材质与降噪优化"]):
        text(276 + 489 * j, 190, t, 25, FG, True, "mm")
    cuts, _, ct = canvas(2016, 1340)
    ct(42, 57, "局部    /    误差检查", 41, FG, True)
    ct(
        42,
        117,
        "各图均取中央 480 × 300 原像素。最后一列为优化档与 Cycles 的线性绝对差乘 4，所有列均经 x/(1+x) 后转 sRGB。",
        24,
        SOFT,
    )
    for j, t in enumerate(["Cycles", "内核基线", "优化档", "与 Cycles 的绝对差 × 4"]):
        ct(276 + 489 * j, 178, t, 23, FG, True, "mm")
    for idx, scene in enumerate(subjects):
        keys = [f"{scene}_{seed}" for seed in seeds]
        right = {}
        for key in keys:
            rec = cycles[key]
            assert rec["devices"] and rec["settings"] == {
                **plan["cycles"],
                "samples": spp,
                "seed": plan["cases"][key]["seed"],
            }
            assert (
                rec["shape"] == [h, w, 3] and len(rec["ms"]) == 3 and min(rec["ms"]) > 0
            )
            right[key] = image(stage / "cycles" / (key + ".f32"))
        y0 = 235 + 449 * idx
        draw.rounded_rectangle((25, y0 - 15, 1990, y0 + 410), radius=15, fill=PANEL)
        text(45, y0 + 18, titles[idx], 25, FG, True)
        time = median([median(cycles[k]["ms"]) for k in keys])
        text(501, y0 + 347, f"{time:.1f} ms", 24, FG, True, "rm")
        averaged = {"cycles": a.mean_img(right, scene)}
        timings = {}
        for label in variants:
            chosen = keys if label in group else keys[:1]
            subset = []
            left = {}
            for key in chosen:
                dest = stage / label / key
                rec = load(dest / "actual.json")
                assert (
                    rec["device"] == "metal" and rec["denoiser"] == "oidn-quality-metal"
                )
                assert rec["file_sha256"] == digest(dest / "linear.f32")
                assert (
                    rec["w"] == w
                    and rec["h"] == h
                    and rec["spp"] == spp
                    and rec["seed"] == plan["cases"][key]["seed"]
                )
                assert (
                    rec["warm_ms"] == median(rec["ms"])
                    and len(rec["ms"]) == 3
                    and min(rec["ms"]) > 0
                    and (label not in group or rec["drift"] == 0)
                )
                frame = image(dest / "linear.f32")
                left[key] = frame
                ref = image(stage / "core" / key / "linear.f32")
                diff = np.asarray(frame, dtype=np.float64) - ref
                subset.append(rec)
                records.append(
                    {
                        "case": key,
                        "label": label,
                        "scene": scene,
                        "seed": rec["seed"],
                        "spp": spp,
                        "warm_ms": rec["warm_ms"],
                        "trace_ms": rec["trace_ms"],
                        "denoise_ms": rec["denoise_ms"],
                        "cycles_ms": median(cycles[key]["ms"]),
                        "drift_bytes": rec["drift"],
                        "queued": rec["queued"],
                        "precomputed": rec["precomputed"],
                        "bands": rec["bands"],
                        "nrmse_vs_core_pct": a.nrmse(frame, ref),
                        "max_abs_vs_core": abs(diff).max(),
                        "nrmse_vs_cycles_pct": a.nrmse(frame, right[key]),
                        "mean_vs_cycles_pct": a.meanerr(frame, right[key]),
                    }
                )
            details.append(
                {
                    "scene": scene,
                    "variant": label,
                    "name": labels[label],
                    "repeats": len(chosen),
                    "trace_ms": median(r["trace_ms"] for r in subset),
                    "denoise_ms": median(r["denoise_ms"] for r in subset),
                    "total_ms": median(r["warm_ms"] for r in subset),
                    "seed233_trace_ms": subset[0]["trace_ms"],
                    "seed233_denoise_ms": subset[0]["denoise_ms"],
                    "seed233_total_ms": subset[0]["warm_ms"],
                    "seed233_nrmse_vs_core_pct": next(
                        x["nrmse_vs_core_pct"]
                        for x in records
                        if x["case"] == keys[0] and x["label"] == label
                    ),
                }
            )
            # A failed replay from a single-seed diagnostic cannot
            # substitute its warm-up for a measured image. Invalidate
            # every timing and image comparison from that diagnostic.
            valid = all(v["drift"] == 0 for v in subset)
            details[-1]["validated"] = valid
            if not valid:
                assert len(chosen) == 1 and label not in group
                for key in list(details[-1]):
                    if key.endswith(("_pct", "_ms")):
                        details[-1][key] = ""
                for key in list(records[-1]):
                    if key.endswith(("_ms", "_pct")) or key == "max_abs_vs_core":
                        records[-1][key] = ""
            if len(chosen) == 3:
                averaged[label] = a.mean_img(left, scene)
                r = a.compare_pair(
                    "physics", scene, plan["cases"], left, right, left, right
                )
                extra = keys[-1]
                t = median(v["warm_ms"] for v in subset)
                c = abs(a.meanerr(left[extra], right[extra]))
                q = a.nrmse(left[extra], right[extra])
                rows.append(
                    {
                        "label": label,
                        **r,
                        "extra_seed": seeds[-1],
                        "extra_nrmse_pct": q,
                        "extra_mean_abs_pct": c,
                        "neo_ms": t,
                        "cycles_ms": time,
                        "linear_pass": r["passed"]
                        and r["spatial_passed"]
                        and q <= 6
                        and c <= 2,
                    }
                )
                timings[label] = t
                j = {"reference": 1, "core": 2, "queued": 3}[label]
                color = MINT if rows[-1]["linear_pass"] else GOLD
                text(
                    48 + 489 * j,
                    y0 + 347,
                    f"误差 {r['nrmse_pct']:.2f}%",
                    23,
                    color,
                    True,
                )
                text(
                    501 + 489 * j,
                    y0 + 347,
                    "撤回计时" if label == "reference" else f"{t:.1f} ms",
                    24,
                    FG,
                    True,
                    "rm",
                )
        for j, label in enumerate(["cycles", "reference", "core", "queued"]):
            panel.paste(tile(averaged[label], 464, 261), (44 + 489 * j, y0 + 55))
        text(48, y0 + 387, "线性图    /    两种子", 18, SOFT)
        for j, label in enumerate(["cycles", "core", "queued", "diff"]):
            f = (
                averaged[label]
                if label != "diff"
                else 4 * abs(averaged["queued"] - averaged["cycles"])
            )
            cuts.paste(
                tile(f[66:366, 144:624], 480, 300), (36 + 489 * j, 246 + 369 * idx)
            )
        ct(39, 221 + 369 * idx, titles[idx], 21, MINT, True)
        print(
            scene, round(time, 2), timings, rows[-1]["nrmse_pct"], rows[-1]["delta_pct"]
        )
    text(
        42,
        1585,
        "产品导出文件与 R2 微场景分列。空间误差上限 6%，平均值偏差上限 2%。只列实测时间，不折算成同画质倍数。",
        22,
        SOFT,
    )
    prof = []
    for scene in subjects:
        for label in ["core", "queued"]:
            p = stage / "passes" / scene / label
            data = (p / "gpu.log").read_text()
            values = re.findall(
                r"resolve=([.0-9]+)ms traversal=([.0-9]+)ms .* shading=([.0-9]+)ms shadow traversal=([.0-9]+)ms",
                data,
            )
            assert len(values) == 4
            queue, hit, shade, shadow = [
                median(map(float, v)) for v in zip(*values[1:])
            ]
            prof.append(
                {
                    "scene": scene,
                    "variant": label,
                    "spp": 4,
                    "queue_ms": queue,
                    "hit_ms": hit,
                    "shade_ms": shade,
                    "shadow_ms": shadow,
                    "shading_pct": 100 * shade / (queue + hit + shade + shadow),
                }
            )
    a.save(stage / "passes.csv", prof)
    panel.save(stage / "compare.png")
    cuts.save(stage / "detail.png")
    # This snapshot only reduced legacy batch size. The legacy control
    # lacked the requested drain policy and has to be measured again.
    for row in [*records, *rows, *details]:
        if row.get("label", row.get("variant")) == "reference":
            for col in row:
                if col.endswith("_ms") and col != "cycles_ms":
                    row[col] = ""
            if "validated" in row:
                row["validated"] = False
    for name, data in [("raw", records), ("speed", rows), ("ablation", details)]:
        a.save(stage / (name + ".csv"), data)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
