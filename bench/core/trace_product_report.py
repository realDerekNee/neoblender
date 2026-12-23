"""Blind-film compare against the timed R70 Cycles output, no renderer access."""

import re
import sys
from statistics import median

import numpy as np
import product_metal as pm
import trace_adaptive as ta
import trace_match as tm
from paired_pacing import save
from physics_r2_report import FG, GOLD, MINT, SOFT, canvas
from product_linear import image, load, tile
from trace_attribution import allocation
from trace_breakdown import SAFE
from trace_panels import TITLES, counters
from trace_products import plan, reference, seed_set, settings

LABELS = {
    "old": "原路径",
    "curve": "方向曲线",
    "low": "短试采 + 双预滤",
    "quick": "短试采 + 快档",
    "high": "12 样本 + 单次高档",
    "dual": "12 样本 + 分区双预滤",
    "full": "12 样本 + 全图双预滤",
    "fast": "新内核",
    "mat": "材质特化",
    "net": "分区 OIDN 快档",
    "native": "Metal 原生",
    "pilot": "分段停采 + 快档",
    "ref": "新内核对照",
}


# Timings from the same *actual* frame, adding exactly to warm_ms.
def measure(dest, record):
    i = record["ms"].index(record["warm_ms"])
    frames = (dest / "gpu.log").read_text().split("hb: metal wf")[1:]
    assert len(frames) == 4
    f = frames[i + 1]
    elapsed = record["warm_ms"]
    trace, den = record["trace"][i], record["den"][i]
    aux = re.findall(r"nb: guide commands=(\d+) pixel_cap=(\d+) max_ms=([\d.]+)", f)
    guides = re.findall(r"hb: gpu guide\s+([\d.]+) ms", f)
    assert len(aux) == len(guides) <= 1
    if aux:
        assert int(aux[0][1]) == 32768 and int(aux[0][0]) > 1
    return {
        "ms": elapsed,
        "trace_ms": trace,
        "denoise_ms": den,
        "other_ms": elapsed - trace - den,
        "gpu_ms": float(re.search(r"hb: gpu kernel\s+([\d.]+) ms", f)[1]),
        "guide_ms": float(guides[0]) if aux else 0,
        "guide_commands": int(aux[0][0]) if aux else 0,
        "max_guide_ms": max(
            [0.0]
            + [
                float(x)
                for x in re.findall(r"pixel_cap=\d+ max_ms=([\d.]+)", "\n".join(frames))
            ]
        ),
        **allocation(dest),
    }


def qualify(a, spec, sc, left, right, stats, profile="physics"):
    ids = tuple(s["seed"] for s in stats)
    assert ids in (
        seed_set(75),
        seed_set(79),
        (1877, 7937, 16381),
        (1571, 5657, 13859),
        (7127, 11939, 29017),
        (3041, 18427, 44119),
        (13147, 33857, 52813),
        (16319, 37447, 57163),
        (1931, 25997, 48647),
    )
    third = stats[-1]
    if ids == pm.seeds:
        assert tuple(a.SEEDS) == ids[:2]
        ind = a.compare_pair(profile, sc, spec["cases"], left, right, left, right)
    else:
        # R2 compare_pair fixes the original two seed IDs. Preserve the
        # real keys in the new holdout, using its same metrics directly.
        p, q = [f"{sc}_{k}" for k in ids[:2]]
        x = (left[p] + left[q]) / 2
        y = (right[p] + right[q]) / 2
        energy, error = a.meanerr(x, y), a.nrmse(x, y)

        def half(pair):
            return 50 * np.sqrt(np.mean((pair[p] - pair[q]) ** 2) / np.mean(y**2))

        ind = {
            "passed": abs(energy) <= 2,
            "spatial_passed": error <= 6,
            "nrmse_pct": error,
            "delta_pct": energy,
            "neo_half_error_pct": half(left),
            "cycles_half_error_pct": half(right),
            "clip_gap_pp": 0,
        }
        # New confirmation also requires each individual film.
        ind["passed"] = ind["passed"] and all(
            t["raw_pct"] <= 6 and abs(t["bias_pct"]) <= 2 for t in stats
        )
    ok = bool(
        ind["passed"]
        and ind["spatial_passed"]
        and third["raw_pct"] <= 6
        and abs(third["bias_pct"]) <= 2
        and all(x["drift"] == 0 and x["same_schedule"] for x in stats)
    )
    return {
        "qualified": ok,
        "spatial_pct": ind["nrmse_pct"],
        "bias_pct": ind["delta_pct"],
        "third_pct": third["raw_pct"],
        "third_bias_pct": third["bias_pct"],
        "neo_half_pct": ind["neo_half_error_pct"],
        "cy_half_pct": ind["cycles_half_error_pct"],
        "clip_pp": ind["clip_gap_pp"],
    }


def assess(root, n):
    sys.path.insert(0, str(tm.timed.AUDIT))
    import accept as a

    d = root / f"round{n}"
    cy = d / "cycles" if n == 79 else root / "round70/cycles"
    spec = reference(root, n)
    records = ta.tc.verify(cy, spec)
    for directory in (d, cy.parent):
        assert 0 < load(directory / "lease.json")["seconds"] < 600
    batch = load(d / "batch.json")
    assert plan(n) == batch
    counters(d)
    _, modes = settings(n)
    rows = []
    seeds = []
    width = 40 + 500 * (len(modes) + 1)
    panel, _, txt = canvas(width, 1060)
    txt(40, 51, f"第 {n} 轮    /    成片物理验收", 38, FG, True)
    txt(
        width - 36,
        51,
        "1280 × 720    ·    128 spp 上限    ·    自适应 0.05",
        22,
        MINT,
        False,
        "rm",
    )
    for j, label in enumerate(["Cycles Metal", *[LABELS.get(m, m) for m in modes]]):
        txt(40 + j * 500, 120, label, 26, FG, True)
    for idx, scene in enumerate(SAFE):
        keys = [f"{scene}_{s}" for s in seed_set(n)]
        y = 175 + idx * 431
        txt(40, y, TITLES[scene], 22, MINT, True)
        right = {k: image(cy / (k + ".f32"), 1280, 720).astype(float) for k in keys}
        cycles = median(median(records[k]["ms"]) for k in keys)
        panel.paste(tile((right[keys[0]] + right[keys[1]]) / 2, 464, 261), (40, y + 28))
        txt(40, y + 323, f"{cycles:.1f} ms", 26)
        txt(
            40,
            y + 365,
            "本轮全新种子计时帧" if n == 79 else "第 70 轮同设置计时帧",
            21,
            SOFT,
        )
        for j, (mode, overrides) in enumerate(modes.items(), 1):
            left = {}
            stats = []
            for seed, k in zip(seed_set(n), keys, strict=True):
                dest = d / scene / f"{mode}_{seed}"
                record = load(dest / "actual.json")
                p = load(dest / "plan.json")
                assert (
                    p["sha256"] == batch["sha"]
                    and p["input"] == spec["cases"][k]["sha256"]
                )
                flags = {**pm.common, "SEED": str(seed), **overrides}
                assert flags == p["flags"]
                assert (
                    flags["NB_ADAPTIVE"] == "0.05"
                    and flags["NB_PHYSICS_REFERENCE"] == "1"
                )
                log = (dest / "gpu.log").read_text()
                assert "Metal retry" not in log and log.count("backoff=true") == 4
                assert ("core=true" in log) == (flags["NB_RENDER_CORE"] == "1")
                assert ("preset=true fixed=true" in log) == (
                    flags.get("NB_CORE_TRACE") == "1"
                )
                assert log.count("steps 14, batch 1, adapt 0.250") == 4
                assert log.count("materials=true") == (
                    4 if flags.get("NB_CORE_MATERIALS") == "1" else 0
                )
                assert log.count("nb: adaptive relative error active") == (
                    4 if flags.get("NB_CORE_ERROR") == "1" else 0
                )
                if flags.get("NB_CORE_CURVES") and scene == SAFE[0]:
                    assert re.search(r"nb: coated curve count=[1-9]", log)
                resolve = flags.get("NB_GLASS_RESOLVE") == "1" and scene == SAFE[1]
                assert log.count("nb: glass resolve ") == (4 if resolve else 0)
                if flags.get("NB_CORE_NET"):
                    assert log.count("prefilter albedo=false normal=false") == 4
                assert record["device"] == "metal" and not any(record["limits"])
                assert (record["w"], record["h"], record["spp"], record["seed"]) == (
                    1280,
                    720,
                    128,
                    seed,
                )
                assert (
                    len(record["ms"]) == 3
                    and 0
                    < min(record["ms"])
                    <= median(record["ms"])
                    == record["warm_ms"]
                )
                assert pm.digest(dest / "linear.f32") == record["linear_hash"]
                rgb = left[k] = image(dest / "linear.f32", 1280, 720).astype(float)
                sr = {
                    "scene": scene,
                    "mode": mode,
                    "seed": seed,
                    **measure(dest, record),
                    "denoiser": record["denoiser"],
                    "glass_resolve": resolve,
                    "gradient_ratio": np.sqrt(
                        sum(np.square(np.diff(rgb, axis=t)).sum() for t in [0, 1])
                        / sum(
                            np.square(np.diff(right[k], axis=t)).sum() for t in [0, 1]
                        )
                    ),
                    "gradient_error": np.sqrt(
                        sum(
                            np.square(np.diff(rgb - right[k], axis=t)).sum()
                            for t in [0, 1]
                        )
                        / sum(
                            np.square(np.diff(right[k], axis=t)).sum() for t in [0, 1]
                        )
                    ),
                    "raw_pct": a.nrmse(rgb, right[k]),
                    "bias_pct": a.meanerr(rgb, right[k]),
                    "drift": record["drift"],
                    "cy_ms": median(records[k]["ms"]),
                    "cy_sha256": pm.digest(cy / (k + ".f32")),
                    "neo_sha256": record["linear_hash"],
                }
                seeds.append(sr)
                stats.append(sr)
            q = qualify(a, spec, scene, left, right, stats)
            mid = sorted(stats, key=lambda x: x["ms"])[1]
            ok = q["qualified"]
            # Nonstandard denoisers are explicitly a separate frontier.
            strict = all(
                s["denoiser"] == "oidn-quality-metal" for s in stats
            ) and not any(
                k in flags for k in ["NB_CORE_AUX", "NB_CORE_FOCUS", "NB_CORE_NET"]
            )
            item = {
                "scene": scene,
                "mode": mode,
                "cycles_ms": cycles,
                **{
                    k: mid[k]
                    for k in [
                        "ms",
                        "trace_ms",
                        "denoise_ms",
                        "other_ms",
                        "gpu_ms",
                        "avg_spp",
                        "guide_ms",
                        "guide_commands",
                    ]
                },
                "max_guide_ms": max(s["max_guide_ms"] for s in stats),
                **q,
                "same_filter": strict,
                "glass_resolve": mid["glass_resolve"],
                "speedup": cycles / mid["ms"] if ok and strict else "",
                "alternative_ratio": cycles / mid["ms"] if ok and not strict else "",
            }
            rows.append(item)
            x = 40 + 500 * j
            panel.paste(
                tile((left[keys[0]] + left[keys[1]]) / 2, 464, 261), (x, y + 28)
            )
            txt(
                x,
                y + 323,
                f"{mid['ms']:.1f} ms    {'通过' if ok else '未通过'}",
                25,
                MINT if ok else GOLD,
                True,
            )
            txt(
                x,
                y + 365,
                f"能量 {q['bias_pct']:+.2f}%   线性 {q['spatial_pct']:.2f}%   独立 {q['third_pct']:.2f}%",
                20,
                SOFT,
            )
            print(
                scene,
                mode,
                *(
                    round(item[k], 3)
                    for k in (
                        "ms",
                        "trace_ms",
                        "denoise_ms",
                        "avg_spp",
                        "bias_pct",
                        "spatial_pct",
                        "third_pct",
                        "third_bias_pct",
                    )
                ),
                ok,
            )
    panel.save(d / "compare.png")
    save(d / "speed.csv", rows)
    save(d / "seed.csv", seeds)
    assert np.all(np.isfinite([r["ms"] for r in rows]))
