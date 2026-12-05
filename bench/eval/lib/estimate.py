"""Pre-run token / cost estimate (no API calls).

Per attempt (task x track x sample):
  input  = (system + user prompt tokens, o200k) * tokenizer_factor[provider]
  output = (reference solution tokens * code_mult + 60 reply framing) * tokenizer_factor + reasoning_tokens
  repair (if enabled) on a fraction `repair_rate` of attempts:
           input  = first input + first visible reply + ~120 + error text (~250)
           output = same as the first output
Reasoning/thinking tokens are billed as output by all three providers and dominate the uncertainty, so
three scenarios are reported. `hard_cap` = every call spends max_tokens and every attempt repairs:
the most a run can cost with the given --max-tokens (before the runner's budget stop).
"""

import json
import os

from . import backends, execute, prompts, score

PRICES_PATH = os.path.join(execute.EVAL_DIR, "config", "prices.json")

SCENARIOS = {
    #        code_mult  reasoning tokens/call  repair_rate
    "low":  {"code_mult": 1.0, "reasoning": 1000, "repair_rate": 0.10},
    "mid":  {"code_mult": 1.5, "reasoning": 4000, "repair_rate": 0.25},
    "high": {"code_mult": 2.5, "reasoning": 12000, "repair_rate": 0.50},
}
REPLY_FRAMING = 60
REPAIR_EXTRA = 120 + 250
MSG_OVERHEAD = 10


def load_prices():
    return json.load(open(PRICES_PATH))


def token_profile(task_ids, tracks, bpy_variant="bpy"):
    """o200k token counts per (task, track): system, user, reference code."""
    sys_tok = {tr: prompts.count_tokens(prompts.system_prompt(tr, bpy_variant)) for tr in tracks}
    rows = {}
    for tid in task_ids:
        t = score.load_task(tid)
        for tr in tracks:
            rows[(tid, tr)] = {"system": sys_tok[tr], "user": prompts.count_tokens(prompts.user_prompt(t, tr)),
                               "ref_code": prompts.count_tokens(score.ref_source(t, tr))}
    return sys_tok, rows


def estimate(model_specs, task_ids, tracks, samples, repair, max_tokens, bpy_variant="bpy", prices=None):
    prices = prices or load_prices()
    factors = prices.get("tokenizer_factor_vs_o200k", {})
    _, prof = token_profile(task_ids, tracks, bpy_variant)
    out = []
    for spec in model_specs:
        prov, model = backends.parse_spec(spec)
        price = backends.price_for(spec, prices)
        f = factors.get(prov, 1.0)
        for tr in tracks:
            row = {"model": spec, "provider": prov, "track": tr, "priced": bool(price),
                   "attempts": len(task_ids) * samples, "price": price}
            for name, sc in list(SCENARIOS.items()) + [("hard_cap", None)]:
                tin = tout = calls = 0.0
                for tid in task_ids:
                    p = prof[(tid, tr)]
                    in0 = (p["system"] + p["user"] + MSG_OVERHEAD) * f
                    if sc is None:
                        out0, vis, rr = float(max_tokens), float(max_tokens), 1.0 if repair else 0.0
                    else:
                        vis = (p["ref_code"] * sc["code_mult"] + REPLY_FRAMING) * f
                        out0 = min(float(max_tokens), vis + sc["reasoning"])
                        rr = sc["repair_rate"] if repair else 0.0
                    in1 = in0 + vis + REPAIR_EXTRA * f
                    tin += samples * (in0 + rr * in1)
                    tout += samples * (out0 + rr * out0)
                    calls += samples * (1 + rr)
                cost = None
                if price:
                    cost = tin * price["input_per_mtok"] / 1e6 + tout * price["output_per_mtok"] / 1e6
                row[name] = {"input_tokens": round(tin), "output_tokens": round(tout), "calls": round(calls, 1),
                             "cost_usd": None if cost is None else round(cost, 2)}
            out.append(row)
    return out, prof


def totals(rows, scenario):
    return sum((r[scenario]["cost_usd"] or 0.0) for r in rows)
