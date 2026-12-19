"""End-to-end speed budgets. Compute medians across all tested seeds, including misses."""

import json
import sys
from statistics import median

from product_score import (
    best_baselines,
    controls,
    legacy_gate,
    require_historical,
    root,
    rows_of,
    subjects,
)
from score import csvout, records

require_historical(sys.argv[2])
d = root / sys.argv[2]
data = list(rows_of(d / ("tuned.csv" if d.name == "round20" else "shared.csv")))
rows = []
for s in subjects:
    trials = [r for r in data if r["scene"] == s]
    expected = {365, 2027, 7919} if d.name == "round21" else {42, 909, 175}
    if (d / "recipe.json").exists():
        expected = set(json.loads((d / "recipe.json").read_text())["seeds"])
    assert len(trials) == 3 and {int(r["seed"]) for r in trials} == expected
    target, base = best_baselines(s)
    strict = int(d.name[5:]) >= 33
    legacy = sum(legacy_gate(r, target) for r in trials)
    matched = sum(legacy_gate(r, base["classic"]) for r in trials)
    if strict:
        target = base["cycles"]
    classic = float(base["classic"]["ms"])
    cycles = float(base["cycles"]["ms"])
    goal = min(classic, cycles) / 10
    total = median(float(r["ms"]) for r in trials)
    trace = median(float(r["trace_ms"]) for r in trials)
    denoise = median(float(r["denoise_ms"]) for r in trials)
    passed = sum(r["passed"] == "True" for r in trials)
    assert all((v["passed"] == "True") == legacy_gate(v, target) for v in trials)
    rows.append(
        {
            "scene": s,
            "trials": len(trials),
            "passed": passed,
            **({"classic_passed": matched, "legacy_passed": legacy} if strict else {}),
            "classic_ms": classic,
            "cycles_ms": cycles,
            "median_total_ms": total,
            "median_trace_ms": trace,
            "median_denoise_ms": denoise,
            "vs_classic": round(classic / total, 3) if passed == len(trials) and (not strict or matched == 3) else "",
            "vs_cycles": round(cycles / total, 3) if passed == len(trials) else "",
            "both_10x_ms": round(goal, 4),
            "ms_left_after_denoising": round(goal - denoise, 4),
            "required_speedup": round(total / goal, 3),
            "min_psnr_margin": round(min(float(r["psnr"]) for r in trials) - float(target["psnr"]), 5),
            "min_ssim_margin": round(min(float(r["ssim"]) for r in trials) - float(target["ssim"]), 7),
            "min_detail_margin": round(
                min(float(r["edge_db"]) for r in trials) - float(target["edge_db"]), 5
            ),
        }
    )
csvout(d / "budget.csv", rows)

# Each shared setting, unlike a sweep, ran alone in its own process.
# The benchmark measures only the render call. The PNG for quality
# assessment is from the last repeat, not an independent first-call image.
first = []
for s in subjects:
    (classic,) = records(controls / f"{s}_control.jsonl")
    cycles = json.loads((controls / "cycles_check" / f"{s}.json").read_text())
    trials = [v for v in data if v["scene"] == s]
    for v in trials:
        (current,) = records(d / (s + "_" + v["setting"] + ".jsonl"))
        assert current["spp"] == int(v["spp"]) and current["device"] == "metal"
        ok = v["passed"] == "True"
        first.append(
            {
                "scene": s,
                "seed": v["seed"],
                "classic_ms": round(classic["first_ms"], 3),
                "cycles_ms": round(cycles["first_ms"], 3),
                "first_ms": round(current["first_ms"], 3),
                "warm_ms": round(current["warm_ms"], 3),
                "eval_ms": round(current["eval_ms"], 3),
                "vs_classic_first": round(classic["first_ms"] / current["first_ms"], 3) if ok and v["vs_classic"] else "",
                "vs_cycles_first": round(cycles["first_ms"] / current["first_ms"], 3) if ok else "",
                "passed": ok,
            }
        )
csvout(d / "first.csv", first)
