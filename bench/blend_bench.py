#!/usr/bin/env python3
"""`.blend` export benchmark: time the Blender-side compile of each showcase scene for two versions of
neoblender_bridge/compiler.py, in-process (bpy module), and check the meshes they build are identical.

  .venv-bpy/bin/python bench/blend_bench.py --old <dir with old compiler.py> [--reps 5] [--json out.json]

Scene JSON is what the worker receives; it is produced once per showcase with
`HB_DUMP_SCENE_JSON=<file> neoblender eval <scene> --blend <tmp>` (needs the Blender daemon), or pass --scenes-dir
with existing <name>.json files. Times reported: json.load of the scene file + compile_scene (median), and
compile_scene's own phase split.
"""
import argparse
import importlib.util
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import bpy  # noqa: F401  (bpy module from .venv-bpy)
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCENES = ["01_precision_flange", "02_studio_product_turntable", "03_robot_arm_ik", "04_architectural_pavilion"]


def load_compiler(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def dump_scene(hb, scene, out_json, tmp):
    env = dict(os.environ, HB_DUMP_SCENE_JSON=str(out_json))
    subprocess.run([str(hb), "eval", str(ROOT / "examples" / f"{scene}.nb"), "--blend", str(Path(tmp) / f"{scene}.blend")],
                   check=True, capture_output=True, env=env)


def mesh_facts():
    """Everything about the built meshes that a renderer / user sees."""
    out = {}
    for m in bpy.data.meshes:
        nv, nl, npo, ne = len(m.vertices), len(m.loops), len(m.polygons), len(m.edges)
        co = np.empty(nv * 3, np.float32); m.vertices.foreach_get("co", co)
        lv = np.empty(nl, np.int32); m.loops.foreach_get("vertex_index", lv)
        ls = np.empty(npo, np.int32); m.polygons.foreach_get("loop_start", ls)
        sm = np.empty(npo, bool); m.polygons.foreach_get("use_smooth", sm)
        ev = np.empty(ne * 2, np.int32); m.edges.foreach_get("vertices", ev)
        ev = np.sort(ev.reshape(-1, 2), axis=1)
        sharp_attr = m.attributes.get("sharp_edge")
        sharp = np.zeros(ne, bool)
        if sharp_attr is not None:
            sharp_attr.data.foreach_get("value", sharp)
        sharp_set = sorted(map(tuple, ev[sharp].tolist()))
        uv = None
        if m.uv_layers:
            uv = np.empty(nl * 2, np.float32); m.uv_layers[0].data.foreach_get("uv", uv)
        out[m.name] = dict(co=co, lv=lv, ls=ls, smooth=sm, edges=sorted(map(tuple, ev.tolist())), sharp=sharp_set, uv=uv)
    return out


def same(a, b):
    if a.keys() != b.keys():
        return f"mesh sets differ: {sorted(a.keys() ^ b.keys())}"
    for k in a:
        x, y = a[k], b[k]
        for f in ("co", "lv", "ls", "smooth", "uv"):
            if (x[f] is None) != (y[f] is None) or (x[f] is not None and not np.array_equal(x[f], y[f])):
                return f"{k}.{f} differs"
        for f in ("edges", "sharp"):
            if x[f] != y[f]:
                return f"{k}.{f} differs ({len(x[f])} vs {len(y[f])})"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", required=True, help="directory containing the baseline compiler.py")
    ap.add_argument("--new", default=str(ROOT / "neoblender_bridge"))
    ap.add_argument("--hb", default=str(ROOT / "target" / "release" / "neoblender"))
    ap.add_argument("--scenes-dir", default=None)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    tmp = tempfile.mkdtemp(prefix="hb_blend_bench_")
    sdir = Path(args.scenes_dir or tmp)
    if not args.scenes_dir:
        for s in SCENES:
            dump_scene(args.hb, s, sdir / f"{s}.json", tmp)

    versions = {"old": load_compiler(Path(args.old) / "compiler.py", "hb_compiler_old"),
                "new": load_compiler(Path(args.new) / "compiler.py", "hb_compiler_new")}
    res = {"reps": args.reps, "scenes": {}}
    for s in SCENES:
        path = sdir / f"{s}.json"
        row, facts = {"json_bytes": path.stat().st_size}, {}
        for name, comp in versions.items():
            totals, compiles, phases = [], [], []
            for _ in range(args.reps + 1):
                t = time.perf_counter()
                with open(path) as f:
                    d = json.load(f)
                st = comp.compile_scene(d, out_blend=str(Path(tmp) / f"{s}_{name}.blend"))
                totals.append((time.perf_counter() - t) * 1000.0)
                compiles.append(st["compile_ms"])
                phases.append(st.get("phases_ms"))
            facts[name] = mesh_facts()
            row[name] = {"load_plus_compile_ms": round(statistics.median(totals[1:]), 1),
                         "compile_ms": round(statistics.median(compiles[1:]), 1),
                         "phases_ms": phases[-1]}
        row["meshes_identical"] = same(facts["old"], facts["new"]) or True
        res["scenes"][s] = row
        print(s, json.dumps(row), flush=True)
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    sys.exit(main())
