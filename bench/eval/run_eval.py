#!/usr/bin/env python3
"""HyperBlend DSL vs raw bpy: end-to-end LLM evaluation runner.

Offline (no API calls; replays stored responses from bench/eval/replay/<set>/):
    python bench/eval/run_eval.py --models replay:ref,replay:broken --repair --run replay_check

Paid run (refuses to start without --approve-spend; stops issuing calls when the budget is spent):
    python bench/eval/run_eval.py \
        --models anthropic:claude-opus-5-5,openai:gpt-6.2-astra,google:gemini-4-carbon \
        --samples 3 --repair --jobs 6 --run frontier_v1 --approve-spend 120

Outputs bench/eval/results/<run>/: attempts.jsonl (one line per task x track x sample), summary.{md,json},
run.json, responses/<model>/<task>/<track>/s<k>[.repair].md (raw replies; same layout as a replay set, so
`--models replay:results/<run>/responses/<model>` re-scores a paid run offline), work/ (git-ignored).
A rerun with the same --run resumes: finished attempts are skipped, so an interrupted paid run never pays twice.
"""

import argparse
import concurrent.futures
import datetime
import json
import os
import re
import subprocess
import sys
import threading
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import backends, estimate, execute, prompts, report, score  # noqa: E402

RESULTS = os.path.join(execute.EVAL_DIR, "results")
TRACKS = ("hb", "bpy")


def slug(s):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s).strip("_")


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=execute.ROOT, capture_output=True, text=True).stdout.strip()
    except OSError:
        return None


_ABS = re.compile(r"(/(?:Users|home|private|var|opt|tmp)/[^\s'\"<>:]*)")


def sanitize_error(err, wd):
    """Error text goes back to the model in the repair turn: strip local paths (user/project names)."""
    s = err or ""
    for p in {os.path.realpath(wd), os.path.abspath(wd)}:
        s = s.replace(p + os.sep, "").replace(p, ".")
    s = s.replace(os.path.join(execute.EVAL_DIR, "lib", "bpy_harness.py"), "harness.py")

    def repl(m):
        path = m.group(1)
        i = path.find("site-packages/")
        if i >= 0:
            return "<site-packages>/" + path[i + len("site-packages/"):]
        return "<path>/" + os.path.basename(path)
    return _ABS.sub(repl, s)


class Budget:
    def __init__(self, limit_usd):
        self.limit = limit_usd
        self.spent = 0.0
        self.lock = threading.Lock()

    def can_spend(self):
        with self.lock:
            return self.limit is None or self.spent < self.limit

    def add(self, usd):
        with self.lock:
            self.spent += usd


def run_attempt(args, spec, task, track, sample, refs, run_dir, budget, prices):
    prov, model = backends.parse_spec(spec)
    mslug = slug(spec if prov != "replay" else "replay_" + model)
    price = backends.price_for(spec, prices)
    if prov == "replay" and args.price_as:
        price = prices["models"].get(args.price_as)
    system = prompts.system_prompt(track, args.bpy_prompt)
    messages = [{"role": "user", "content": prompts.user_prompt(task, track)}]
    rec = {"run": os.path.basename(run_dir), "model": spec, "provider": prov, "model_id": model, "track": track,
           "task": task["id"], "category": task["category"], "sample": sample, "status": "ok", "api_error": None,
           "turns": [], "time": datetime.datetime.now().isoformat(timespec="seconds")}
    resp_dir = os.path.join(run_dir, "responses", mslug, task["id"], track)
    os.makedirs(resp_dir, exist_ok=True)
    n_turns = 2 if args.repair else 1
    for turn in range(n_turns):
        if prov != "replay" and not budget.can_spend():
            rec["status"] = "skipped_budget" if turn == 0 else rec["status"]
            break
        try:
            r = backends.call(spec, system, messages, args.max_tokens, effort=args.effort,
                              ctx={"task": task["id"], "track": track, "sample": sample, "turn": turn},
                              http_retries=args.http_retries)
        except backends.ApiError as e:
            if turn == 0:
                rec["status"] = "api_error"
            rec["api_error"] = str(e)[:1000]
            break
        cost = backends.cost_usd(r["usage"], price)
        if prov != "replay":
            budget.add(cost)
        rpath = os.path.join(resp_dir, f"s{sample}{'.repair' if turn else ''}.md")
        with open(rpath, "w") as f:
            f.write(r["text"])
        code, contract_ok = prompts.extract_code(r["text"], track)
        wd = os.path.join(run_dir, "work", mslug, task["id"], track, f"s{sample}", f"t{turn}")
        if not code.strip():
            res = {"tool": track, "ran": False, "error": "the reply contained no code", "wall_ms": None, "lint": None}
        else:
            res = execute.run(track, code, wd, task["frames"])
        m = score.jsonable(score.score(task, res, refs))
        if not code.strip():
            m["fail_reason"] = "no_code"
        t = {"turn": turn, "usage": r["usage"], "usage_source": r["usage_source"], "latency_ms": round(r["latency_ms"], 1),
             "stop_reason": r["stop_reason"], "request_id": r["request_id"], "cost_usd": round(cost, 6),
             "contract_ok": contract_ok, "code_tokens": prompts.count_tokens(code), "code_lines": len(code.strip().splitlines()),
             "response": os.path.relpath(rpath, run_dir), "metrics": m, "pass": bool(m["pass"])}
        if not m["ran"] and res.get("error"):
            t["error"] = sanitize_error(res["error"], wd)[-1500:]
        rec["turns"].append(t)
        if m["ran"] or turn + 1 >= n_turns:
            break
        # Repair only when the program did not run (error, timeout, no output, no code): the model gets the
        # error text, never the score.
        err = t.get("error") or "the script did not produce output.glb"
        if not code.strip():
            err = "Your reply did not contain a fenced code block with the script."
        messages = messages + [{"role": "assistant", "content": r["text"]}, {"role": "user", "content": prompts.repair_prompt(err)}]
    ts = rec["turns"]
    rec["pass_at_1"] = bool(ts and ts[0]["pass"])
    rec["pass_after_repair"] = bool(ts and any(t["pass"] for t in ts))
    rec["repaired"] = len(ts) > 1
    rec["input_tokens"] = sum(t["usage"]["input_tokens"] for t in ts)
    rec["output_tokens"] = sum(t["usage"]["output_tokens"] for t in ts)
    rec["cost_usd"] = round(sum(t["cost_usd"] for t in ts), 6)
    rec["latency_ms"] = round(sum(t["latency_ms"] for t in ts), 1)
    if rec["status"] == "ok" and not ts:
        rec["status"] = "api_error"
    return rec


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", required=True, help="comma list of provider:model (anthropic|openai|google|replay)")
    ap.add_argument("--tracks", default="hb,bpy")
    ap.add_argument("--tasks", default="", help="comma list of task ids or prefixes (default: all)")
    ap.add_argument("--samples", type=int, default=1, help="independent samples per task x track (Pass@1 averages them)")
    ap.add_argument("--repair", action="store_true", help="one repair turn with the error text when the program fails to run")
    ap.add_argument("--run", default=None, help="run name (results/<run>/); default: timestamp")
    ap.add_argument("--max-tokens", type=int, default=16000, help="output cap per call (includes reasoning tokens)")
    ap.add_argument("--effort", default=None, help="reasoning effort passed to the provider (default: provider default)")
    ap.add_argument("--bpy-prompt", default="bpy", choices=("bpy", "bpy_bare"), help="bpy system prompt variant")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--http-retries", type=int, default=0, help="retries on 429/5xx/network errors (default off)")
    ap.add_argument("--approve-spend", type=float, default=None,
                    help="USD budget approved for paid API calls; required for any non-replay model")
    ap.add_argument("--force-budget", action="store_true", help="start even if the mid estimate exceeds --approve-spend")
    ap.add_argument("--price-as", default=None, help="replay only: price replayed tokens as this model (what-if cost)")
    ap.add_argument("--dry-run", action="store_true", help="print the plan, prompt sizes and cost estimate; call nothing")
    ap.add_argument("--print-prompt", default=None, metavar="TASK:TRACK", help="print the exact prompts and exit")
    return ap.parse_args(argv)


def select_tasks(spec):
    all_ids = score.list_tasks()
    if not spec:
        return all_ids
    want = [s.strip() for s in spec.split(",") if s.strip()]
    ids = [t for t in all_ids if any(t == w or t.startswith(w) for w in want)]
    if not ids:
        raise SystemExit(f"no tasks match {spec}")
    return ids


def main(argv=None):
    args = parse_args(argv)
    specs = [s.strip() for s in args.models.split(",") if s.strip()]
    tracks = [t.strip() for t in args.tracks.split(",") if t.strip()]
    for t in tracks:
        if t not in TRACKS:
            raise SystemExit(f"unknown track {t}")
    task_ids = select_tasks(args.tasks)
    prices = estimate.load_prices()

    if args.print_prompt:
        tid, tr = args.print_prompt.split(":")
        t = score.load_task(select_tasks(tid)[0])
        print("=== SYSTEM ===\n" + prompts.system_prompt(tr, args.bpy_prompt) + "\n=== USER ===\n" + prompts.user_prompt(t, tr))
        return 0

    # Subscription CLIs (claudecode:) are not billed per token: no --approve-spend needed (costs are API-equivalent).
    paid = [s for s in specs if backends.parse_spec(s)[0] not in ("replay", "claudecode")]
    est_rows, _ = estimate.estimate(paid, task_ids, tracks, args.samples, args.repair, args.max_tokens, args.bpy_prompt, prices) if paid else ([], None)
    n_calls = len(specs) * len(task_ids) * len(tracks) * args.samples
    print(f"plan: {len(specs)} model(s) x {len(task_ids)} tasks x {len(tracks)} tracks x {args.samples} samples = {n_calls} attempts"
          f"{' (+ repair turns on failures)' if args.repair else ''}")
    if paid:
        for r in est_rows:
            print(f"  {r['model']:<34} {r['track']:<4} est. cost low ${r['low']['cost_usd']}  mid ${r['mid']['cost_usd']}  "
                  f"high ${r['high']['cost_usd']}  hard cap ${r['hard_cap']['cost_usd']}" if r["priced"] else
                  f"  {r['model']:<34} {r['track']:<4} NO PRICE in config/prices.json")
        mid, high = estimate.totals(est_rows, "mid"), estimate.totals(est_rows, "high")
        print(f"  total estimate: mid ${mid:.2f}, high ${high:.2f}, hard cap ${estimate.totals(est_rows, 'hard_cap'):.2f}")
        if not prices.get("verified"):
            print("  WARNING: config/prices.json is marked unverified; check provider pricing pages.")
    if args.dry_run:
        return 0
    if paid:
        budget_usd = args.approve_spend
        if budget_usd is None and os.environ.get("HB_EVAL_APPROVED_USD"):
            budget_usd = float(os.environ["HB_EVAL_APPROVED_USD"])
        if budget_usd is None:
            print("REFUSING: paid models requested without --approve-spend USD (DK approval required before spending).")
            return 2
        unpriced = [r["model"] for r in est_rows if not r["priced"]]
        if unpriced:
            print(f"REFUSING: no price for {sorted(set(unpriced))}; add them to config/prices.json so the budget can be enforced.")
            return 2
        if estimate.totals(est_rows, "mid") > budget_usd and not args.force_budget:
            print(f"REFUSING: mid estimate exceeds approved ${budget_usd:.2f} (use --force-budget to start anyway; "
                  "the run still stops at the budget).")
            return 2
    else:
        budget_usd = None
    budget = Budget(budget_usd)

    run = args.run or datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = os.path.join(RESULTS, run)
    os.makedirs(run_dir, exist_ok=True)
    jsonl = os.path.join(run_dir, "attempts.jsonl")
    done = {(r["model"], r["task"], r["track"], r["sample"]) for r in report.load_attempts(jsonl) if r["status"] == "ok"}
    meta = {"run": run, "started": datetime.datetime.now().isoformat(timespec="seconds"), "git_commit": git_commit(),
            "args": vars(args), "models": specs, "tracks": tracks, "tasks": task_ids, "iou_threshold": score.TAU,
            "prices_verified": prices.get("verified"), "budget_usd": budget_usd,
            "system_prompt_tokens": {tr: prompts.count_tokens(prompts.system_prompt(tr, args.bpy_prompt)) for tr in tracks}}
    json.dump(meta, open(os.path.join(run_dir, "run.json"), "w"), indent=1)

    print("preparing references ...", flush=True)
    tasks = {tid: score.load_task(tid) for tid in task_ids}
    refs = {tid: score.prepare_refs(tasks[tid]) for tid in task_ids}

    def stored(s, tid, tr, k):
        prov, name = backends.parse_spec(s)
        return prov != "replay" or backends.replay_available(name, tid, tr, k)

    jobs = [(s, tid, tr, k) for s in specs for tid in task_ids for tr in tracks for k in range(args.samples)
            if (s, tid, tr, k) not in done and stored(s, tid, tr, k)]
    for s in specs:
        if backends.parse_spec(s)[0] == "replay":
            n_missing = sum(not stored(s, tid, tr, k) for tid in task_ids for tr in tracks for k in range(args.samples))
            if n_missing:
                print(f"  note: {s} has no stored reply for {n_missing} attempt(s); skipped")
    print(f"running {len(jobs)} attempt(s) ({len(done)} already done) with {args.jobs} job(s) ...", flush=True)
    lock = threading.Lock()
    t0 = time.perf_counter()
    n_done = 0

    def work(j):
        s, tid, tr, k = j
        try:
            return run_attempt(args, s, tasks[tid], tr, k, refs[tid], run_dir, budget, prices)
        except Exception as e:  # noqa: BLE001 - a harness bug must not lose the other attempts
            return {"run": run, "model": s, "provider": backends.parse_spec(s)[0], "model_id": backends.parse_spec(s)[1],
                    "track": tr, "task": tid, "category": tasks[tid]["category"], "sample": k, "status": "harness_error",
                    "api_error": f"{e}\n{traceback.format_exc(limit=5)}", "turns": [], "pass_at_1": False,
                    "pass_after_repair": False, "repaired": False, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0,
                    "latency_ms": 0.0}

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.jobs)) as ex:
        for rec in ex.map(work, jobs):
            with lock:
                with open(jsonl, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                n_done += 1
                ts = rec["turns"]
                tag = rec["status"] if rec["status"] != "ok" else ("PASS" if rec["pass_at_1"] else
                                                                  ("pass+r" if rec["pass_after_repair"] else "fail"))
                m0 = ts[0]["metrics"] if ts else {}
                why = m0.get("fail_reason") or ""
                print(f"[{n_done}/{len(jobs)}] {rec['model']:<28} {rec['track']:<3} {rec['task']:<22} s{rec['sample']} "
                      f"{tag:<6} iou={m0.get('iou')} {why} ${rec['cost_usd']:.4f}"
                      + (f" ({rec['api_error'][:120]})" if rec.get("api_error") else ""), flush=True)
    meta["finished"] = datetime.datetime.now().isoformat(timespec="seconds")
    meta["elapsed_s"] = round(time.perf_counter() - t0, 1)
    meta["spent_usd"] = round(budget.spent, 4)
    json.dump(meta, open(os.path.join(run_dir, "run.json"), "w"), indent=1)
    s = report.summarize(run_dir, meta)
    print(open(os.path.join(run_dir, "summary.md")).read())
    print(f"results: {os.path.relpath(run_dir, execute.ROOT)}  (spent ${budget.spent:.2f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
