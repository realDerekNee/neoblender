"""Score one executed attempt against a task's reference solutions.

Pass@1 for an attempt =
    ran (exit 0, non-empty output.glb)
    AND geometry IoU >= threshold vs the best-matching reference
        static task   : IoU of the exported .glb (rest pose)
        animated task : min IoU over the task's `anim_frames`, from each tool's native evaluator
    AND every occupancy probe (task "probes": points that must be solid / empty) holds
    AND every task check (materials, lights, camera, keyframes, bone tips, ...) passes.
"Best-matching reference" = max over the hb and bpy reference solutions (both verified to agree).
"""

import json
import os
import shutil

import numpy as np

from . import checks as checks_mod
from . import execute, facts as facts_mod, glb as glb_mod, voxel

EVAL_DIR = execute.EVAL_DIR
TASKS_DIR = os.path.join(EVAL_DIR, "tasks")
CACHE_DIR = os.path.join(EVAL_DIR, ".cache", "refs")
TAU = execute.CONFIG["iou_threshold"]


def load_task(tid):
    d = os.path.join(TASKS_DIR, tid)
    t = json.load(open(os.path.join(d, "task.json")))
    t["dir"] = d
    t.setdefault("rest_frame", 0)
    frames = set(t.get("frames", [t["rest_frame"]]))
    frames.add(t["rest_frame"])
    frames.update(t.get("anim_frames", []))
    for c in t.get("checks", []):
        if "frame" in c:
            frames.add(c["frame"])
    t["frames"] = sorted(frames)
    return t


def list_tasks():
    return sorted(d for d in os.listdir(TASKS_DIR) if os.path.exists(os.path.join(TASKS_DIR, d, "task.json")))


REF_FILES = {"hb": "ref.hb", "bpy": "ref_bpy.py"}


def ref_source(task, tool):
    return open(os.path.join(task["dir"], REF_FILES[tool])).read()


def prepare_refs(task, force=False):
    """Execute both reference solutions once (cached by source text) -> {tool: Loaded}."""
    out = {}
    for tool in ("hb", "bpy"):
        src = ref_source(task, tool)
        wd = os.path.join(CACHE_DIR, task["id"], tool)
        stamp = os.path.join(wd, "source.txt")
        fresh = (not force and os.path.exists(stamp) and open(stamp).read() == src + repr(task["frames"])
                 and os.path.exists(os.path.join(wd, "result.json")))
        if not fresh:
            if os.path.exists(wd):
                shutil.rmtree(wd)
            res = execute.run(tool, src, wd, task["frames"])
            json.dump(res, open(os.path.join(wd, "result.json"), "w"), indent=1)
            open(stamp, "w").write(src + repr(task["frames"]))
        res = json.load(open(os.path.join(wd, "result.json")))
        if not res.get("ran"):
            raise RuntimeError(f"reference {task['id']}/{tool} failed: {res.get('error')}")
        out[tool] = load_result(res)
    return out


class Loaded:
    def __init__(self, res, meshes, ground, glb_info, fx):
        self.res = res
        self.meshes = meshes      # non-ground glb soups (rest pose)
        self.ground = ground
        self.glb_info = glb_info
        self.facts = fx


def load_result(res):
    g = glb_mod.read_glb(res["glb"])
    meshes, ground = voxel.split_ground(g["meshes"])
    fx = facts_mod.load(res["facts"], res["tool"]) if res.get("facts") else None
    return Loaded(res, meshes, ground, g, fx)


def _nonground(soups):
    return [m for m in soups if len(m[1]) and not voxel.is_ground(m[1])]


def score(task, res, refs):
    """res: execute.run(...) result for the candidate. Returns a metrics dict (JSON-serializable)."""
    m = {"ran": bool(res.get("ran")), "error": res.get("error"), "wall_ms": res.get("wall_ms"),
         "script_ms": res.get("script_ms"), "timeout": res.get("timeout", False)}
    if res.get("lint") is not None:
        m["lint_count"] = res["lint"]["count"]
        m["lint_errors"] = res["lint"]["errors"]
        m["lint_kinds"] = res["lint"]["kinds"]
    m["pass"] = False
    if not m["ran"]:
        m["fail_reason"] = "timeout" if m["timeout"] else "error"
        return m
    try:
        cand = load_result(res)
    except Exception as e:  # noqa: BLE001 - unreadable output is a candidate failure
        m["ran"] = False
        m["error"] = f"unreadable output.glb / facts: {e}"
        m["fail_reason"] = "bad_output"
        return m
    m["n_objects"] = len({name for name, _, _ in cand.meshes})
    # Tool-neutral topology check on the delivered meshes (hb also reports its own TOPO lint).
    bnd = nm = n_open = 0
    for _, V, F in cand.meshes:
        b, n = voxel.open_edges(V, F)
        bnd, nm, n_open = bnd + b, nm + n, n_open + (1 if (b or n) else 0)
    m["open_edges"], m["nonmanifold_edges"], m["meshes_not_watertight"] = bnd, nm, n_open
    m["n_ground_planes"] = len(cand.ground)
    m["glb_anim_channels"] = cand.glb_info["n_animation_channels"]
    if not cand.meshes:
        m["fail_reason"] = "empty_scene"
        m["iou"] = 0.0
        return m

    probes = task.get("probes")
    # Rest-pose geometry from the deliverable (.glb), vs each reference.
    per_ref = {}
    for tool, ref in refs.items():
        per_ref[tool] = voxel.compare(ref.meshes, cand.meshes, probes, res=task.get("voxel_res"))
    best_tool = max(per_ref, key=lambda k: per_ref[k]["iou"])
    best = per_ref[best_tool]
    m["iou_glb"] = round(best["iou"], 4)
    m["iou_glb_vs"] = {k: round(v["iou"], 4) for k, v in per_ref.items()}
    m["best_ref"] = best_tool
    m["vol_rel_err"] = None if best["vol_rel_err"] is None else round(best["vol_rel_err"], 4)
    m["bbox_err"] = round(best["bbox_err"], 4)
    m["bbox_err_rel"] = None if best["bbox_err_rel"] is None else round(best["bbox_err_rel"], 4)
    probe_ok = True
    if probes:
        pr = best["probes"]
        m["probes_failed"] = ([f"solid{p}" for p, ok in zip(probes.get("solid", []), pr["solid"]) if not ok] +
                              [f"empty{p}" for p, ok in zip(probes.get("empty", []), pr["empty"]) if not ok])
        probe_ok = not m["probes_failed"]

    fx = cand.facts
    rest = task["rest_frame"]
    # Native rest geometry (diagnostic: does the .glb match what the tool evaluated?)
    if fx is not None and fx.frames:
        try:
            nat = _nonground(fx.frame(rest)["meshes"])
            m["iou_native_rest"] = round(voxel.compare(refs[best_tool].meshes, nat, res=task.get("voxel_res"))["iou"], 4) if nat else 0.0
            # exporter faithfulness: the candidate's own .glb vs its own native evaluation
            m["iou_glb_vs_native"] = round(voxel.compare(nat, cand.meshes, res=task.get("voxel_res"))["iou"], 4) if nat else 0.0
        except KeyError:
            pass

    anim_ok = True
    if task.get("anim_frames"):
        if fx is None:
            anim_ok = False
            m["anim_error"] = "no native facts"
        else:
            per_frame = {}
            for f in task["anim_frames"]:
                cm = _nonground(fx.frame(f)["meshes"])
                best_f = 0.0
                for tool, ref in refs.items():
                    rm = _nonground(ref.facts.frame(f)["meshes"])
                    if rm and cm:
                        best_f = max(best_f, voxel.compare(rm, cm, res=task.get("voxel_res"))["iou"])
                per_frame[str(f)] = round(best_f, 4)
            m["iou_frames"] = per_frame
            m["iou_anim_min"] = min(per_frame.values())
            anim_ok = m["iou_anim_min"] >= TAU
        m["iou"] = m.get("iou_anim_min", 0.0)
        geo_ok = anim_ok
    else:
        m["iou"] = m["iou_glb"]
        geo_ok = m["iou_glb"] >= TAU

    chk = []
    if task.get("checks"):
        if fx is None:
            chk = [{"type": c["type"], "name": c.get("name", c["type"]), "pass": False, "detail": "no facts"} for c in task["checks"]]
        else:
            chk = checks_mod.run_checks(fx, task["checks"], rest)
    m["checks"] = chk
    m["checks_passed"] = sum(c["pass"] for c in chk)
    m["checks_total"] = len(chk)
    checks_ok = all(c["pass"] for c in chk)
    m["pass"] = bool(geo_ok and probe_ok and checks_ok)
    if not m["pass"]:
        m["fail_reason"] = "geometry" if not geo_ok else ("probe" if not probe_ok else "check")
    return m


def jsonable(o):
    if isinstance(o, dict):
        return {k: jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o
