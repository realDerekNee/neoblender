"""Extend the physical Metal pairs to core-off and adaptive Studio runs."""

import json
import os
import sys
from pathlib import Path
from statistics import median

import metal_batch as mb
import numpy as np
import product_metal as pm
import r2_timing as trace
from physics_r2_report import FG, GOLD, MINT, SOFT, canvas, read
from product_linear import image, load, tile

# Match the public adaptive threshold and cap. Convergence implementations
# are deliberately distinct, so compare the actual timed frames as well.
PILOT = {
    "NB_CORE_FOCUS": "12",
    "NB_CORE_REFINE": "40",
    "NB_CORE_OPAQUE_REFINE": "32",
    "NB_CORE_SURROUND": "8",
    "NB_CORE_EARLY_SPAN": "1",
    "NB_CORE_RECT": "2",
    "NB_CORE_STABLE": "3",
    "NB_CORE_DARK": "1",
    "NB_CORE_DIM": "4",
}
SAMPLES = {
    "old": {**pm.flags["reference"], "NB_ADAPTIVE": "0.05"},
    "pilot": {**pm.flags["roi"], **PILOT, "NB_ADAPTIVE": "0.05"},
    "full": {**pm.flags["queued"], **PILOT, "NB_ADAPTIVE": "0.05"},
}


def plan(root):
    cfg = pm.config(root)
    cfg["cycles"].update(
        use_adaptive_sampling=True,
        adaptive_threshold=float(np.float32(0.05)),
        adaptive_min_samples=0,
    )
    cfg["switches"] = SAMPLES
    cfg["common"] = {**cfg["common"], "NB_ADAPTIVE": "0.05"}
    return cfg


def original(root, d):
    d.mkdir(exist_ok=True)
    cfg = load(root / "round53/neo/settings.json")
    cfg["NB_RENDER_CORE"] = "0"
    (d / "settings.json").write_text(json.dumps(cfg))
    output = mb.run_child(
        [str(trace.BINARY), str(root / "round53/cycles/plan.json"), str(d), "metal"],
        {**os.environ, **cfg},
        d / "metal.log",
    )
    rows = [json.loads(x) for x in output.splitlines() if x.startswith("{")]
    assert len(rows) == 18 and all(
        x["device"] == "metal" and x["denoiser"] == "none" for x in rows
    )
    (d / "actual.json").write_text(json.dumps({x["name"]: x for x in rows}, indent=2))


def worker(root, stage):
    mb.locked()
    original(root, stage / "original")
    folder = stage / "cycles"
    assert (stage / "cycles.py").read_text() == pm.blender_script()
    mb.run_child(
        [
            mb.BLENDER,
            "--background",
            "--factory-startup",
            "--python-exit-code",
            "2",
            "--python",
            str(stage / "cycles.py"),
            "--",
            str(folder / "plan.json"),
        ],
        os.environ,
        folder / "blender.log",
    )
    assert len(load(folder / "actual.json")) == len(pm.seeds) * len(pm.subjects)
    for seed in pm.seeds:
        for scene in pm.subjects:
            for key, flags in SAMPLES.items():
                pm.run_neo(stage, scene, seed, key, switches=flags)


def score_small(a, root, d):
    src = root / "round53"
    ref = d / "original"
    opts = load(src / "cycles/plan.json")
    cfg = load(src / "neo/settings.json")
    assert load(ref / "settings.json") == {**cfg, "NB_RENDER_CORE": "0"}
    new = {k: a.rgb(src / "neo", k, v) for k, v in opts["cases"].items()}
    old = {k: a.rgb(ref, k, v) for k, v in opts["cases"].items()}
    cyc = {k: a.rgb(src / "cycles", k, v) for k, v in opts["cases"].items()}
    records = load(ref / "actual.json")
    valid = {r["case"]: r for r in read(src / "speed.csv")}
    rows = []
    for case in a.PAIRS:
        item = valid[case]
        comp = a.compare_pair("physics", case, opts["cases"], old, cyc, old, cyc)
        keys = [f"{case}_{s}" for s in a.SEEDS]
        for k in keys:
            assert (
                records[k]["device"] == "metal"
                and records[k]["seed"] == opts["cases"][k]["seed"]
            )
            assert (
                records[k]["spp"] == opts["cases"][k]["spp"]
                and len(records[k]["ms"]) == 3
            )
        ms = sum(median(records[k]["ms"]) for k in keys) / 2
        err = max(a.nrmse(new[k], old[k]) for k in keys)
        ok = (
            item["qualified"] == "True"
            and comp["passed"]
            and comp["spatial_passed"]
            and err <= 0.01
        )
        rows.append(
            {
                "case": case,
                "old_ms": ms,
                "neo_ms": item["neo_ms"],
                "cycles_ms": item["cycles_ms"],
                "old_nrmse_pct": comp["nrmse_pct"],
                "old_new_peak_pct": err,
                "qualified": ok,
                "old_to_new": ms / float(item["neo_ms"]) if ok else "",
            }
        )
    a.save(d / "fixtures.csv", rows)


def score(root, stage):
    assert 0 < load(stage / "lease.json")["seconds"] < 600
    cfg = load(stage / "cycles/plan.json")
    assert cfg == plan(root)
    sys.path.insert(0, str(trace.AUDIT))
    import accept as a

    score_small(a, root, stage)
    actual = load(stage / "cycles/actual.json")
    rows = []
    panel, _, text = canvas(2016, 1490)
    text(43, 54, "自适应采样    /    同预算复测", 41, FG, True)
    text(1971, 54, "METAL    ·    M4 PRO    /    768 × 432", 24, MINT, True, "rm")
    text(
        44,
        116,
        "上限 64 spp，噪声阈值 0.05。前两种子均值，统一用 x/(1+x) 后转 sRGB。列下依次为耗时与对 Cycles 的空间误差。",
        24,
        SOFT,
    )
    for j, name in enumerate(
        ["Cycles", "原路径", "分配采样 + 全图 OIDN", "分配采样 + 分区 OIDN"]
    ):
        text(275 + 489 * j, 178, name, 24, FG, True, "mm")
    for index, subject in enumerate(pm.subjects):
        keys = [f"{subject}_{s}" for s in pm.seeds]
        for k in keys:
            v = actual[k]
            assert v["settings"] == {
                **cfg["cycles"],
                "seed": cfg["cases"][k]["seed"],
                "samples": pm.spp,
            }
            assert v["devices"] and len(v["ms"]) == 3 and min(v["ms"]) > 0
        cycles = {k: image(stage / "cycles" / (k + ".f32")) for k in keys}
        cy_ms = median(median(actual[k]["ms"]) for k in keys)
        y = 239 + 401 * index
        text(44, y - 17, ["手机", "香水", "音箱"][index], 23, MINT, True)
        panel.paste(tile(a.mean_img(cycles, subject), 464, 261), (44, y + 15))
        text(47, y + 327, f"{cy_ms:.1f} ms", 24, FG, True)
        for j, label in enumerate(["old", "full", "pilot"], 1):
            pics, entries = {}, []
            for k in keys:
                t = stage / label / k
                rec = load(t / "actual.json")
                assert (
                    rec["file_sha256"] == pm.digest(t / "linear.f32")
                    and rec["seed"] == cfg["cases"][k]["seed"]
                )
                assert (
                    rec["device"] == "metal" and rec["denoiser"] == "oidn-quality-metal"
                )
                entries.append(rec)
                pics[k] = image(t / "linear.f32")
            r = a.compare_pair(
                "physics", subject, cfg["cases"], pics, cycles, pics, cycles
            )
            q = a.nrmse(pics[keys[-1]], cycles[keys[-1]])
            bias = a.meanerr(pics[keys[-1]], cycles[keys[-1]])
            accepted = r["passed"] and r["spatial_passed"] and q <= 6 and abs(bias) <= 2
            t = median(v["warm_ms"] for v in entries)
            rows.append(
                {
                    "variant": label,
                    **r,
                    "third_nrmse_pct": q,
                    "third_mean_pct": bias,
                    "drift": max(v["drift"] for v in entries),
                    "roi_runs": sum(v["bands"] for v in entries),
                    "trace_ms": median(v["trace_ms"] for v in entries),
                    "denoise_ms": median(v["denoise_ms"] for v in entries),
                    "total_ms": t,
                    "cycles_ms": cy_ms,
                    "linear_pass": accepted,
                }
            )
            panel.paste(
                tile(a.mean_img(pics, subject), 464, 261), (44 + 489 * j, y + 15)
            )
            text(47 + 489 * j, y + 327, f"{t:.1f} ms", 24, FG, True)
            text(
                500 + 489 * j,
                y + 327,
                f"{r['nrmse_pct']:.2f}%",
                24,
                MINT if accepted else GOLD,
                True,
                "rm",
            )
            print(
                subject,
                label,
                round(t, 2),
                round(cy_ms, 2),
                round(r["nrmse_pct"], 3),
                accepted,
            )
    text(
        43,
        1450,
        "暖色标记未通过线性检查的项目。额外种子和平均能量见表。实测整帧时间包括降噪，不含排队和写图。",
        23,
        SOFT,
    )
    panel.save(stage / "compare.png")
    a.save(stage / "speed.csv", rows)


def main():
    root = Path(sys.argv[1]).resolve()
    stage = root / "round57"
    if sys.argv[2] == "run":
        (stage / "cycles").mkdir(parents=True, exist_ok=True)
        assert not (stage / "lease.json").exists()
        (stage / "cycles/plan.json").write_text(json.dumps(plan(root), indent=2))
        (stage / "cycles.py").write_text(pm.blender_script())
        mb.batch(stage, str(root), "worker")
    elif sys.argv[2] == "worker":
        worker(root, stage)
    elif sys.argv[2] == "score":
        score(root, stage)
    else:
        raise ValueError(sys.argv[2])


if __name__ == "__main__":
    main()
