"""Aggregate attempts.jsonl into summary.json + summary.md."""

import json
import math
import os
import statistics
from collections import defaultdict

FAIL_KEYS = ("no_code", "error", "timeout", "bad_output", "empty_scene", "geometry", "probe", "check")


def load_attempts(path):
    """Last record per (model, task, track, sample) wins (resumed runs append)."""
    recs = {}
    if not os.path.exists(path):
        return []
    for ln in open(path):
        ln = ln.strip()
        if not ln:
            continue
        r = json.loads(ln)
        recs[(r["model"], r["task"], r["track"], r["sample"])] = r
    return list(recs.values())


def wilson(k, n, z=1.96):
    if n == 0:
        return (None, None)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(max(0.0, c - h), 3), round(min(1.0, c + h), 3))


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 4) if xs else None


def _median(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.median(xs), 4) if xs else None


def group_stats(rs, repair_enabled):
    ok = [r for r in rs if r["status"] == "ok"]
    n = len(ok)
    st = {"attempts": n, "api_errors": sum(r["status"] == "api_error" for r in rs),
          "skipped_budget": sum(r["status"] == "skipped_budget" for r in rs)}
    if not n:
        return st
    t0 = [r["turns"][0] for r in ok]
    m0 = [t["metrics"] for t in t0]
    k1 = sum(r["pass_at_1"] for r in ok)
    kr = sum(r["pass_after_repair"] for r in ok)
    st["pass_at_1"] = round(k1 / n, 4)
    st["pass_at_1_ci95"] = wilson(k1, n)
    st["pass_at_1_repair"] = round(kr / n, 4) if repair_enabled else None
    st["repair_turns"] = sum(r["repaired"] for r in ok)
    st["repair_fixed"] = sum(r["repaired"] and r["pass_after_repair"] for r in ok)
    st["ran_at_1"] = _mean([1.0 if m.get("ran") else 0.0 for m in m0])
    st["ran_after_repair"] = _mean([1.0 if any(t["metrics"].get("ran") for t in r["turns"]) else 0.0 for r in ok])
    st["contract_ok"] = _mean([1.0 if t.get("contract_ok") else 0.0 for t in t0])
    st["iou_mean"] = _mean([m.get("iou") or 0.0 for m in m0])
    st["iou_median_ran"] = _median([m.get("iou") for m in m0 if m.get("ran")])
    cp = sum(m.get("checks_passed", 0) for m in m0 if m.get("ran"))
    ct = sum(m.get("checks_total", 0) for m in m0 if m.get("ran"))
    st["checks_rate_ran"] = round(cp / ct, 4) if ct else None
    lint = [m.get("lint_errors") for m in m0 if m.get("ran") and m.get("lint_errors") is not None]
    st["lint_errors_mean"] = _mean(lint) if lint else None
    st["lint_clean_rate"] = _mean([1.0 if not x else 0.0 for x in lint]) if lint else None
    fr = defaultdict(int)
    for r, m in zip(ok, m0):
        if not r["pass_at_1"]:
            fr[m.get("fail_reason") or "other"] += 1
    st["fail_reasons_at_1"] = dict(fr)
    st["input_tokens_mean"] = _mean([t["usage"]["input_tokens"] for t in t0])
    st["output_tokens_mean"] = _mean([t["usage"]["output_tokens"] for t in t0])
    rt = [t["usage"].get("reasoning_tokens") for t in t0 if t["usage"].get("reasoning_tokens") is not None]
    st["reasoning_tokens_mean"] = _mean(rt) if rt else None
    st["code_tokens_mean"] = _mean([t.get("code_tokens") for t in t0])
    st["code_tokens_median"] = _median([t.get("code_tokens") for t in t0])
    st["code_tokens_mean_passing"] = _mean([t.get("code_tokens") for r, t in zip(ok, t0) if r["pass_at_1"]])
    st["token_source"] = sorted({t.get("usage_source") for r in ok for t in r["turns"]})
    st["cost_usd_total"] = round(sum(r["cost_usd"] for r in ok), 4)
    st["cost_usd_per_attempt"] = round(st["cost_usd_total"] / n, 5)
    st["cost_usd_per_pass"] = round(st["cost_usd_total"] / kr, 5) if kr else None
    st["latency_ms_mean"] = _mean([t.get("latency_ms") for t in t0])
    st["exec_wall_ms_mean"] = _mean([m.get("wall_ms") for m in m0 if m.get("wall_ms") is not None])
    st["exec_wall_ms_median"] = _median([m.get("wall_ms") for m in m0 if m.get("wall_ms") is not None])
    return st


def summarize(run_dir, meta=None):
    recs = load_attempts(os.path.join(run_dir, "attempts.jsonl"))
    meta = meta or (json.load(open(os.path.join(run_dir, "run.json"))) if os.path.exists(os.path.join(run_dir, "run.json")) else {})
    repair = bool(meta.get("args", {}).get("repair"))
    by_mt = defaultdict(list)
    by_cat = defaultdict(list)
    by_task = defaultdict(list)
    for r in recs:
        by_mt[(r["model"], r["track"])].append(r)
        by_cat[(r["model"], r["track"], r["category"])].append(r)
        by_task[(r["model"], r["track"], r["task"])].append(r)
    overall = [{"model": m, "track": t, **group_stats(rs, repair)} for (m, t), rs in sorted(by_mt.items())]
    cats = [{"model": m, "track": t, "category": c, **{k: v for k, v in group_stats(rs, repair).items()
                                                       if k in ("attempts", "pass_at_1", "pass_at_1_repair", "iou_mean")}}
            for (m, t, c), rs in sorted(by_cat.items())]
    tasks = []
    for (m, t, tid), rs in sorted(by_task.items()):
        ok = [r for r in rs if r["status"] == "ok"]
        tasks.append({"model": m, "track": t, "task": tid, "n": len(ok),
                      "pass_at_1": sum(r["pass_at_1"] for r in ok), "pass_after_repair": sum(r["pass_after_repair"] for r in ok),
                      "iou_mean": _mean([r["turns"][0]["metrics"].get("iou") or 0.0 for r in ok]),
                      "fail_reasons": sorted({r["turns"][0]["metrics"].get("fail_reason") for r in ok if not r["pass_at_1"]} - {None})})
    # paired hb vs bpy per model (per-task pass rates)
    paired = []
    for m in sorted({r["model"] for r in recs}):
        th = {x["task"]: x for x in tasks if x["model"] == m and x["track"] == "hb" and x["n"]}
        tb = {x["task"]: x for x in tasks if x["model"] == m and x["track"] == "bpy" and x["n"]}
        common = sorted(set(th) & set(tb))
        if not common:
            continue
        d = [th[k]["pass_at_1"] / th[k]["n"] - tb[k]["pass_at_1"] / tb[k]["n"] for k in common]
        paired.append({"model": m, "tasks": len(common), "hb_better": sum(x > 0 for x in d), "bpy_better": sum(x < 0 for x in d),
                       "tied": sum(x == 0 for x in d), "mean_diff_pass_at_1": round(sum(d) / len(d), 4)})
    out = {"run": os.path.basename(run_dir.rstrip("/")), "meta": meta, "overall": overall, "by_category": cats,
           "by_task": tasks, "paired": paired}
    json.dump(out, open(os.path.join(run_dir, "summary.json"), "w"), indent=1)
    open(os.path.join(run_dir, "summary.md"), "w").write(to_markdown(out, repair))
    return out


def _f(v, pct=False, nd=3):
    if v is None:
        return "–"
    if pct:
        return f"{100 * v:.1f}%"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def to_markdown(s, repair):
    meta = s.get("meta", {})
    a = meta.get("args", {})
    L = [f"# Eval run `{s['run']}`", ""]
    if meta:
        L += [f"- started {meta.get('started')}, git `{meta.get('git_commit')}`, tasks {len(meta.get('tasks', []))}, "
              f"samples {a.get('samples')}, repair {'on' if repair else 'off'}, max_tokens {a.get('max_tokens')}, "
              f"effort {a.get('effort') or 'provider default'}, bpy prompt `{a.get('bpy_prompt')}`, IoU threshold {meta.get('iou_threshold')}",
              f"- prices verified: {meta.get('prices_verified')}" + (f"; replay tokens priced as `{a.get('price_as')}`" if a.get("price_as") else ""), ""]
    L += ["## Overall", "",
          "| model | track | n | Pass@1 (95% CI) | Pass@1+repair | ran@1 | contract | IoU mean | IoU med (ran) | checks (ran) | hb lint err | in tok | out tok | code tok | cost $ | $/pass | latency s | exec s |",
          "|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|"]
    for o in s["overall"]:
        if not o.get("attempts"):
            L.append(f"| {o['model']} | {o['track']} | 0 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – |")
            continue
        ci = o["pass_at_1_ci95"]
        L.append(f"| {o['model']} | {o['track']} | {o['attempts']} | {_f(o['pass_at_1'], True)} ({_f(ci[0], True)}–{_f(ci[1], True)}) | "
                 f"{_f(o['pass_at_1_repair'], True)} | {_f(o['ran_at_1'], True)} | {_f(o['contract_ok'], True)} | {_f(o['iou_mean'])} | "
                 f"{_f(o['iou_median_ran'])} | {_f(o['checks_rate_ran'], True)} | {_f(o['lint_errors_mean'], nd=2)} | "
                 f"{_f(o['input_tokens_mean'], nd=0)} | {_f(o['output_tokens_mean'], nd=0)} | {_f(o['code_tokens_mean'], nd=0)} | "
                 f"{_f(o['cost_usd_total'], nd=2)} | {_f(o['cost_usd_per_pass'], nd=4)} | "
                 f"{_f(None if o['latency_ms_mean'] is None else o['latency_ms_mean'] / 1000, nd=1)} | "
                 f"{_f(None if o['exec_wall_ms_mean'] is None else o['exec_wall_ms_mean'] / 1000, nd=2)} |")
    errs = [o for o in s["overall"] if o.get("api_errors") or o.get("skipped_budget")]
    if errs:
        L += ["", "API errors / budget skips (excluded from rates): " +
              ", ".join(f"{o['model']}/{o['track']}: {o.get('api_errors', 0)} err, {o.get('skipped_budget', 0)} skipped" for o in errs)]
    L += ["", "Fail reasons at first attempt:", ""]
    for o in s["overall"]:
        if o.get("fail_reasons_at_1"):
            L.append(f"- {o['model']} / {o['track']}: " + ", ".join(f"{k} {v}" for k, v in sorted(o["fail_reasons_at_1"].items())))
    if s["paired"]:
        L += ["", "## hb vs bpy (paired by task, Pass@1)", "", "| model | tasks | hb better | bpy better | tied | mean Δ (hb − bpy) |", "|---|--:|--:|--:|--:|--:|"]
        for p in s["paired"]:
            L.append(f"| {p['model']} | {p['tasks']} | {p['hb_better']} | {p['bpy_better']} | {p['tied']} | {_f(p['mean_diff_pass_at_1'], True)} |")
    L += ["", "## By category (Pass@1)", ""]
    cats = sorted({c["category"] for c in s["by_category"]})
    cols = sorted({(c["model"], c["track"]) for c in s["by_category"]})
    L += ["| category | " + " | ".join(f"{m} {t}" for m, t in cols) + " |", "|---|" + "--:|" * len(cols)]
    idx = {(c["model"], c["track"], c["category"]): c for c in s["by_category"]}
    for cat in cats:
        L.append(f"| {cat} | " + " | ".join(_f(idx.get((m, t, cat), {}).get("pass_at_1"), True) for m, t in cols) + " |")
    L += ["", "## By task (passes / samples; `+r` = after repair)", ""]
    tids = sorted({x["task"] for x in s["by_task"]})
    tix = {(x["model"], x["track"], x["task"]): x for x in s["by_task"]}
    L += ["| task | " + " | ".join(f"{m} {t}" for m, t in cols) + " |", "|---|" + ":-:|" * len(cols)]
    for tid in tids:
        cells = []
        for m, t in cols:
            x = tix.get((m, t, tid))
            if not x or not x["n"]:
                cells.append("–")
                continue
            c = f"{x['pass_at_1']}/{x['n']}"
            if repair and x["pass_after_repair"] != x["pass_at_1"]:
                c += f" ({x['pass_after_repair']}+r)"
            if x["fail_reasons"]:
                c += " " + ",".join(x["fail_reasons"])
            cells.append(c)
        L.append(f"| {tid} | " + " | ".join(cells) + " |")
    return "\n".join(L) + "\n"
