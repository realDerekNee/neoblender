#!/usr/bin/env python3
"""Cost estimate for a paid run (no API calls). Writes bench/eval/results/cost_estimate.{md,json}.

    python bench/eval/estimate_cost.py                       # default frontier lineup, 3 samples, repair on
    python bench/eval/estimate_cost.py --models anthropic:claude-sonnet-5-5,openai:gpt-6.2-sol --samples 1
"""

import argparse
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import estimate, execute, score  # noqa: E402

FRONTIER = "anthropic:claude-opus-5-5,anthropic:claude-fable-5-2,openai:gpt-6.2-astra,google:gemini-4-carbon"
MIDTIER = "anthropic:claude-sonnet-5-5,openai:gpt-6.2-sol,google:gemini-4-neon"


def table(rows, title):
    L = [f"### {title}", "",
         "| model | track | attempts | calls (mid) | input tok (mid) | output tok (mid) | $ low | $ mid | $ high | $ hard cap |",
         "|---|---|--:|--:|--:|--:|--:|--:|--:|--:|"]
    for r in rows:
        L.append(f"| {r['model']} | {r['track']} | {r['attempts']} | {r['mid']['calls']} | {r['mid']['input_tokens']:,} | "
                 f"{r['mid']['output_tokens']:,} | {r['low']['cost_usd']} | {r['mid']['cost_usd']} | {r['high']['cost_usd']} | "
                 f"{r['hard_cap']['cost_usd']} |")
    by_model = {}
    for r in rows:
        b = by_model.setdefault(r["model"], {k: 0.0 for k in ("low", "mid", "high", "hard_cap")})
        for k in b:
            b[k] += r[k]["cost_usd"] or 0.0
    L += ["", "| model | $ low | $ mid | $ high | $ hard cap |", "|---|--:|--:|--:|--:|"]
    for m, b in by_model.items():
        L.append(f"| {m} | {b['low']:.2f} | {b['mid']:.2f} | {b['high']:.2f} | {b['hard_cap']:.2f} |")
    tot = {k: sum(b[k] for b in by_model.values()) for k in ("low", "mid", "high", "hard_cap")}
    L.append(f"| **total** | **{tot['low']:.2f}** | **{tot['mid']:.2f}** | **{tot['high']:.2f}** | **{tot['hard_cap']:.2f}** |")
    return L, tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=FRONTIER)
    ap.add_argument("--alt-models", default=MIDTIER, help="second lineup shown for comparison ('' to skip)")
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--no-repair", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=16000)
    ap.add_argument("--bpy-prompt", default="bpy")
    args = ap.parse_args()
    tasks = score.list_tasks()
    tracks = ["hb", "bpy"]
    repair = not args.no_repair
    prices = estimate.load_prices()
    specs = [s for s in args.models.split(",") if s]
    rows, prof = estimate.estimate(specs, tasks, tracks, args.samples, repair, args.max_tokens, args.bpy_prompt, prices)
    sys_tok, _ = estimate.token_profile(tasks[:1], tracks, args.bpy_prompt)
    stat = {}
    for tr in tracks:
        u = [prof[(t, tr)]["user"] for t in tasks]
        c = [prof[(t, tr)]["ref_code"] for t in tasks]
        stat[tr] = {"system": sys_tok[tr], "user_mean": round(statistics.mean(u), 1), "ref_code_mean": round(statistics.mean(c), 1),
                    "ref_code_median": statistics.median(c), "ref_code_total": sum(c)}
    f = prices["tokenizer_factor_vs_o200k"]
    L = ["# Cost estimate (no API calls made)", "",
         f"Plan: {len(specs)} models × {len(tasks)} tasks × {len(tracks)} tracks × {args.samples} samples = "
         f"{len(specs) * len(tasks) * len(tracks) * args.samples} attempts, repair turn {'on' if repair else 'off'}, "
         f"max_tokens {args.max_tokens}. Prices from `config/prices.json` (**unverified, TO VERIFY**, as of {prices['as_of']}).", "",
         "## Token math", "",
         "Measured with tiktoken `o200k_base` on the actual prompts and reference solutions, then scaled by an assumed "
         f"provider-tokenizer factor (anthropic ×{f['anthropic']}, openai ×{f['openai']}, google ×{f['google']}; TO VERIFY).", "",
         "| track | system prompt | user prompt (mean) | reference solution (mean / median / sum over 24) |", "|---|--:|--:|--:|"]
    for tr in tracks:
        s = stat[tr]
        L.append(f"| {tr} | {s['system']} | {s['user_mean']} | {s['ref_code_mean']} / {s['ref_code_median']} / {s['ref_code_total']} |")
    L += ["", "Per attempt: input = (system + user + 10) × factor; output = (reference tokens × code_mult + 60) × factor + "
          "reasoning tokens (capped at max_tokens). Repair turn (if on) for a fraction of attempts: input = first input + "
          "first reply + ~370 (repair prompt + error), output = first output.", "",
          "| scenario | code_mult | reasoning tokens / call | repair rate |", "|---|--:|--:|--:|"]
    for k, v in estimate.SCENARIOS.items():
        L.append(f"| {k} | {v['code_mult']} | {v['reasoning']} | {int(v['repair_rate'] * 100)}% |")
    L += ["| hard cap | – | every call spends max_tokens | 100% |", "",
          f"Reasoning (thinking) tokens are billed as output by all three providers and dominate the cost; the hb system "
          f"prompt is {stat['hb']['system'] / stat['bpy']['system']:.1f}x the bpy one (it carries SKILL.md), while the hb "
          f"reference solutions are {stat['bpy']['ref_code_mean'] / stat['hb']['ref_code_mean']:.1f}x shorter.", ""]
    t1, tot1 = table(rows, "Frontier lineup")
    L += ["## Estimate", ""] + t1
    out = {"plan": {"models": specs, "tasks": len(tasks), "tracks": tracks, "samples": args.samples, "repair": repair,
                    "max_tokens": args.max_tokens}, "token_stats": stat, "scenarios": estimate.SCENARIOS,
           "rows": rows, "totals": tot1, "prices_verified": prices.get("verified")}
    if args.alt_models:
        alt = [s for s in args.alt_models.split(",") if s]
        rows2, _ = estimate.estimate(alt, tasks, tracks, args.samples, repair, args.max_tokens, args.bpy_prompt, prices)
        t2, tot2 = table(rows2, "Mid-tier lineup (for comparison)")
        L += [""] + t2
        out["alt_rows"], out["alt_totals"] = rows2, tot2
    L += ["", "The runner refuses paid models without `--approve-spend USD`, refuses when the mid estimate exceeds it, and "
          "stops issuing calls once actual spend (from API usage × price table) reaches it."]
    d = os.path.join(execute.EVAL_DIR, "results")
    os.makedirs(d, exist_ok=True)
    json.dump(out, open(os.path.join(d, "cost_estimate.json"), "w"), indent=1)
    open(os.path.join(d, "cost_estimate.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
