#!/usr/bin/env python3
"""Same-machine before/after of the agent-facing CLI stages: two `hb` binaries, old and new run alternately
on every repetition (so load drift hits both equally), fresh process per call.

  python3 bench/stage_ab.py <old hb> <new hb> [--reps 9] [--only modeling|render] [--json out.json]

Per scene and stage it reports the median wall time of the whole `neoblender eval` process and the median of the
CLI's own `DONE: ... total=` figure. Stages: eval only, lint, each exporter, studio quad, 3x3 filmstrip,
the typical agent call (lint + .glb + quad), and the path tracer at its default sample count and at 32 spp.
"""
import argparse
import json
import re
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCENES = ["01_precision_flange", "02_studio_product_turntable", "03_robot_arm_ik", "04_architectural_pavilion"]


def stages(tmp):
    t = lambda name: str(Path(tmp) / name)
    modeling = {
        "eval": [],
        "lint": ["--lint"],
        "glb": ["--out", t("x.glb")],
        "obj": ["--out", t("x.obj")],
        "stl": ["--out", t("x.stl")],
        "3mf": ["--out", t("x.3mf")],
        "usda": ["--out", t("x.usda")],
        "quad": ["--render", t("q.png")],
        "filmstrip": ["--filmstrip", t("f.png")],
        "agent_call": ["--lint", "--out", t("x.glb"), "--render", t("q.png")],
    }
    render = {
        "pathtrace_default": ["--pathtrace", t("p.png"), "-W", "640", "-H", "480"],
        "pathtrace_32spp": ["--pathtrace", t("p.png"), "-W", "640", "-H", "480", "-s", "32"],
    }
    return modeling, render


def run(hb, scene, args):
    t = time.perf_counter()
    out = subprocess.run([hb, "eval", str(ROOT / "examples" / f"{scene}.nb"), *args], capture_output=True, text=True).stdout
    wall = (time.perf_counter() - t) * 1000.0
    m = re.search(r"DONE: eval=[\d.]+ms total=([\d.]+)ms", out)
    return wall, float(m[1]) if m else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("old")
    ap.add_argument("new")
    ap.add_argument("--reps", type=int, default=9)
    ap.add_argument("--only", choices=["modeling", "render"])
    ap.add_argument("--json")
    a = ap.parse_args()
    tmp = tempfile.mkdtemp(prefix="hb_stage_ab_")
    modeling, render = stages(tmp)
    todo = {**({} if a.only == "render" else modeling), **({} if a.only == "modeling" else render)}
    res = {"old": a.old, "new": a.new, "reps": a.reps, "rows": {}}
    for s in SCENES:
        for name, args in todo.items():
            w = {"old": [], "new": []}
            c = {"old": [], "new": []}
            run(a.old, s, args), run(a.new, s, args)  # warm the file cache / GPU once per stage
            for _ in range(a.reps):
                for tag, hb in (("old", a.old), ("new", a.new)):
                    wall, cli = run(hb, s, args)
                    w[tag].append(wall)
                    c[tag].append(cli)
            row = {f"{tag}_{k}": round(statistics.median(v[tag]), 2) for k, v in (("wall_ms", w), ("cli_ms", c)) for tag in v}
            res["rows"][f"{s[:2]}_{name}"] = row
            print(f"{s[:2]} {name:18s} wall {row['old_wall_ms']:8.1f} -> {row['new_wall_ms']:8.1f} ms   "
                  f"cli {row['old_cli_ms']:8.1f} -> {row['new_cli_ms']:8.1f} ms", flush=True)
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
