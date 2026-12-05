#!/usr/bin/env python3
"""Verify every task's two reference solutions agree with each other under the scorer.

For each task: run ref.hb and ref_bpy.py, then score each one *only against the other* (cross IoU,
probes, checks). A task is valid when both cross-scores pass. Also reports hb lint on ref.hb and the
own-.glb-vs-own-native IoU (exporter faithfulness) and open-edge counts.

    python bench/eval/verify_refs.py [task_id ...] [--force]
Writes bench/eval/results/ref_verification.{json,md}.
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import score  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tasks", nargs="*")
    ap.add_argument("--force", action="store_true", help="re-run references even if cached")
    args = ap.parse_args()
    ids = args.tasks or score.list_tasks()
    rows = []
    for tid in ids:
        t = score.load_task(tid)
        t0 = time.perf_counter()
        try:
            refs = score.prepare_refs(t, force=args.force)
        except RuntimeError as e:
            print(f"[{tid}] REFERENCE FAILED: {e}")
            rows.append({"task": tid, "valid": False, "error": str(e)})
            continue
        row = {"task": tid, "category": t["category"]}
        for cand_tool, other in (("hb", "bpy"), ("bpy", "hb")):
            m = score.score(t, refs[cand_tool].res, {other: refs[other]})
            row[cand_tool] = score.jsonable(m)
        row["valid"] = row["hb"]["pass"] and row["bpy"]["pass"]
        row["secs"] = round(time.perf_counter() - t0, 2)
        rows.append(row)
        h, b = row["hb"], row["bpy"]

        def brief(m):
            s = f"iou={m.get('iou')}"
            if m.get("iou_frames"):
                s += f" frames={m['iou_frames']}"
            if m.get("probes_failed"):
                s += f" PROBES={m['probes_failed']}"
            bad = [c for c in m.get("checks", []) if not c["pass"]]
            if bad:
                s += " CHECKS=" + "; ".join(f"{c['name']}: {c['detail']}" for c in bad)
            return s

        print(f"[{tid}] {'OK ' if row['valid'] else 'BAD'} hb->bpyref {brief(h)} | bpy->hbref {brief(b)} | "
              f"hb lint={h.get('lint_count')} {h.get('lint_kinds') or ''} | open edges hb={h.get('open_edges')} bpy={b.get('open_edges')} | "
              f"glb~native hb={h.get('iou_glb_vs_native')} bpy={b.get('iou_glb_vs_native')} ({row['secs']}s)")
    out_dir = os.path.join(score.EVAL_DIR, "results")
    os.makedirs(out_dir, exist_ok=True)
    if not args.tasks:
        json.dump(rows, open(os.path.join(out_dir, "ref_verification.json"), "w"), indent=1)
        write_md(rows, os.path.join(out_dir, "ref_verification.md"))
    n_ok = sum(r.get("valid", False) for r in rows)
    print(f"{n_ok}/{len(rows)} tasks have agreeing references")
    return 0 if n_ok == len(rows) else 1


def write_md(rows, path):
    L = ["# Reference verification", "",
         "Each reference is scored against the *other* tool's reference only (cross-check). "
         "IoU = solid voxel IoU (static: exported .glb; animated: min over sampled frames, native evaluator).", "",
         "| task | valid | IoU hb→bpy ref | IoU bpy→hb ref | probes ok | checks (hb / bpy) | hb lint | open edges (hb / bpy) | own .glb vs own native IoU (hb / bpy) |",
         "|---|:-:|--:|--:|:-:|:-:|---|:-:|:-:|"]
    for r in rows:
        if "hb" not in r:
            L.append(f"| {r['task']} | ✗ | – | – | – | – | {r.get('error', '')[:60]} | – | – |")
            continue
        h, b = r["hb"], r["bpy"]
        probes = "✓" if not (h.get("probes_failed") or b.get("probes_failed")) else "✗"
        lint = ", ".join(f"{k}×{v}" for k, v in (h.get("lint_kinds") or {}).items()) or "clean"
        L.append(f"| {r['task']} | {'✓' if r['valid'] else '✗'} | {h.get('iou')} | {b.get('iou')} | {probes} | "
                 f"{h.get('checks_passed')}/{h.get('checks_total')} / {b.get('checks_passed')}/{b.get('checks_total')} | "
                 f"{lint} | {h.get('open_edges')} / {b.get('open_edges')} | {h.get('iou_glb_vs_native')} / {b.get('iou_glb_vs_native')} |")
    open(path, "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    sys.exit(main())
