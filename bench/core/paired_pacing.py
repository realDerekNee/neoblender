"""Matched single-flight controls and both-guide packed OIDN on 768x432 stills."""

import csv
import json
import re
import sys
from pathlib import Path
from statistics import median

import adaptive_pair as ap
import metal_batch as mb
import product_metal as pm
import r2_timing as timed
from physics_r2_report import FG, GOLD, MINT, SOFT, canvas
from product_linear import image, load, tile

PROGRAM = pm.work / "v57/gpu_bench"
MODES = {
    "fixed_old": pm.flags["reference"],
    "fixed_new": pm.flags["queued"],
    **ap.SAMPLES,
    "packed": {**ap.SAMPLES["full"], "NB_CORE_AUX": "packed", "NB_CORE_ROI": "16"},
}


def plan(root):
    names = {}
    for n, spec in [(56, pm.config(root)), (57, ap.plan(root))]:
        d = root / f"round{n}" / "cycles"
        assert load(d / "plan.json") == spec
        assert (
            0 < load(d / "lease.json")["seconds"] < 600
            if n == 56
            else 0 < load(d.parent / "lease.json")["seconds"] < 600
        )
        names[str(n)] = {
            p.name: pm.digest(p)
            for p in sorted(d.iterdir())
            if p.suffix in (".json", ".f32") and p.name != "lease.json"
        }
        assert len(names[str(n)]) == 11
    return {
        "rev": "6e36b9f",
        "program": pm.digest(PROGRAM),
        "common": pm.common,
        "variants": MODES,
        "sources": names,
    }


def worker(root, d):
    mb.locked()
    assert load(d / "settings.json") == plan(root)
    for seed in pm.seeds:
        for scene in pm.subjects:
            for label, flags in MODES.items():
                pm.run_neo(d, scene, seed, label, switches=flags, program=PROGRAM)
    mb.locked()


def save(file, data):
    with file.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(data)


def verify_execution(log, mode):
    """Validate the actual path taken in every frame against the requested mode."""
    fixed = mode.startswith("fixed_")
    core = mode not in ("old", "fixed_old")
    # Adaptive::new maps the user-facing threshold to 5x for the device.
    expected = "0.000" if fixed else "0.250"
    assert re.findall(r"nb: Metal core=(true|false)", log) == [str(core).lower()] * 4
    assert (
        re.findall(r"steps (\d+), batch (\d+), adapt ([\d.]+),", log)
        == [("14", "1", expected)] * 4
    )
    if mode == "packed":
        assert log.count("oidn region Band") == 4
        assert log.count("oidn[metal]: queued 3 filters") == 4
        packed = re.findall(
            r"network (\d+)x432 prefilter albedo=(\w+) normal=(\w+)", log
        )
        assert len(packed) == 4 and all(
            0 < int(w) < pm.w and i == j == "true" for w, i, j in packed
        )
    elif mode != "pilot":
        assert "oidn region Band" not in log
    assert "region denoise failed" not in log and "Metal retry" not in log
    assert log.count("backoff=true") == 4


def score(root, d):
    assert (
        load(d / "settings.json") == plan(root)
        and 0 < load(d / "lease.json")["seconds"] < 600
    )
    sys.path.insert(0, str(timed.AUDIT))
    import accept as a

    rows, details = [], []
    comparisons = {}
    for name in MODES:
        fixed = name.startswith("fixed_")
        src = root / ("round56" if fixed else "round57") / "cycles"
        cfg = load(src / "plan.json")
        actual = load(src / "actual.json")
        for scene in pm.subjects:
            keys = [f"{scene}_{s}" for s in pm.seeds]
            left, right, entries = {}, {}, []
            for key in keys:
                v = cfg["cases"][key]
                y = actual[key]
                assert y["settings"] == {
                    **cfg["cycles"],
                    "seed": v["seed"],
                    "samples": pm.spp,
                }
                assert y["devices"] and len(y["ms"]) == 3 and min(y["ms"]) > 0
                folder = d / name / key
                rec = load(folder / "actual.json")
                assert (rec["w"], rec["h"], rec["spp"], rec["seed"]) == (
                    pm.w,
                    pm.h,
                    pm.spp,
                    v["seed"],
                )
                assert (
                    rec["device"] == "metal" and rec["denoiser"] == "oidn-quality-metal"
                )
                assert rec["file_sha256"] == pm.digest(folder / "linear.f32")
                log = (folder / "gpu.log").read_text()
                gaps = [int(x) for x in re.findall(r"trace idle gaps=(\d+)", log)]
                assert len(gaps) == 4 and min(gaps) > 0, (key, name, gaps)
                widths = re.findall(
                    r"network (\d+)x432 prefilter albedo=(\w+) normal=(\w+)", log
                )
                verify_execution(log, name)
                assert (
                    len(rec["ms"]) == 3
                    and min(rec["ms"]) > 0
                    and rec["warm_ms"] == median(rec["ms"])
                )
                left[key] = image(folder / "linear.f32").astype(float)
                right[key] = image(src / (key + ".f32")).astype(float)
                entries.append(rec)
                details.append(
                    {
                        "variant": name,
                        "scene": scene,
                        "seed": v["seed"],
                        "min_yields": min(gaps),
                        "max_yields": max(gaps),
                        "widths": " ".join(t[0] for t in widths),
                        "drift_bytes": rec["drift"],
                        "total_ms": rec["warm_ms"] if not rec["drift"] else "",
                        "trace_ms": rec["trace_ms"] if not rec["drift"] else "",
                        "denoise_ms": rec["denoise_ms"] if not rec["drift"] else "",
                    }
                )
            clean = all(e["drift"] == 0 for e in entries)
            metric = a.compare_pair(
                "physics", scene, cfg["cases"], left, right, left, right
            )
            third = a.nrmse(left[keys[-1]], right[keys[-1]])
            delta = a.meanerr(left[keys[-1]], right[keys[-1]])
            t = median(e["warm_ms"] for e in entries)
            rows.append(
                {
                    "variant": name,
                    "scene": scene,
                    "clean": clean,
                    "ms": t if clean else "",
                    "trace_ms": median(e["trace_ms"] for e in entries) if clean else "",
                    "denoise_ms": median(e["denoise_ms"] for e in entries)
                    if clean
                    else "",
                    "cycles_ms": median(median(actual[k]["ms"]) for k in keys),
                    "spatial_pct": metric["nrmse_pct"],
                    "bias_pct": metric["delta_pct"],
                    "third_spatial_pct": third,
                    "third_bias_pct": delta,
                    "packed_runs": sum(e["bands"] for e in entries),
                    "linear_pass": clean
                    and metric["passed"]
                    and metric["spatial_passed"]
                    and third <= 6
                    and abs(delta) <= 2,
                }
            )
            comparisons[(name, scene)] = a.mean_img(left, scene)
            comparisons[("cy_fixed" if fixed else "cycles", scene)] = a.mean_img(
                right, scene
            )
    save(d / "speed.csv", rows)
    save(d / "checks.csv", details)
    chart(d, comparisons, rows)


def chart(d, images, rows):
    grid = {(r["variant"], r["scene"]): r for r in rows}
    for mode, columns in [
        (
            "adaptive",
            [
                ("cycles", "Cycles"),
                ("old", "原路径"),
                ("full", "全图预滤"),
                ("packed", "分区双预滤"),
                ("pilot", "选择性预滤"),
            ],
        ),
        (
            "fixed",
            [
                ("cy_fixed", "Cycles"),
                ("fixed_old", "原路径"),
                ("fixed_new", "内核优化"),
            ],
        ),
    ]:
        width = 430 * len(columns) + 56
        panel, _draw, text = canvas(width, 1344)
        label = "自适应 0.05" if mode == "adaptive" else "固定采样"
        text(40, 52, "产品图   /   " + label, 38, FG, True)
        text(width - 40, 55, "768 × 432    ·    64 spp 上限", 23, MINT, True, "rm")
        text(
            42,
            113,
            "整帧中位时间含降噪，误差对同参数 Cycles 计算。暖色为至少一项未过线。",
            24,
            SOFT,
        )
        for i, (_, title) in enumerate(columns):
            text(241 + 430 * i, 176, title, 25, FG, True, "mm")
        for row, (scene, title) in enumerate(
            zip(pm.subjects, ("手机", "香水", "音箱"))
        ):
            y = 239 + 349 * row
            text(40, y - 17, title, 22, MINT, True)
            for i, (name, _) in enumerate(columns):
                x = 39 + 430 * i
                panel.paste(tile(images[(name, scene)], 408, 230), (x, y + 11))
                variant = columns[1][0] if i == 0 else name
                r = grid[(variant, scene)]
                ms = r["cycles_ms"] if i == 0 else r["ms"]
                text(x + 3, y + 270, f"{ms:.1f} ms" if ms else "计时作废", 22, FG, True)
                if i:
                    text(
                        x + 404,
                        y + 270,
                        f"误差 {r['spatial_pct']:.2f}%",
                        21,
                        MINT if r["linear_pass"] else GOLD,
                        True,
                        "rm",
                    )
                    if ms:
                        text(
                            x + 3,
                            y + 303,
                            f"追踪 {r['trace_ms']:.1f} ms     降噪 {r['denoise_ms']:.1f} ms",
                            19,
                            SOFT,
                        )
        text(
            41,
            1297,
            "两种子均值及独立第三种子均须通过线性检查。图像统一用 x/(1+x) 后转 sRGB。",
            21,
            SOFT,
        )
        panel.save(d / (mode + ".png"))


def main():
    root = Path(sys.argv[1]).resolve()
    d = root / "round61"
    if sys.argv[2] == "run":
        d.mkdir(exist_ok=True)
        assert not (d / "lease.json").exists()
        (d / "settings.json").write_text(json.dumps(plan(root), indent=2))
        mb.batch(d, str(root), "worker")
    elif sys.argv[2] == "worker":
        worker(root, d)
    elif sys.argv[2] == "score":
        score(root, d)
    else:
        raise ValueError(sys.argv[2])


if __name__ == "__main__":
    main()
