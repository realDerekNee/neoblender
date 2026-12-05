"""Run a candidate bpy script in-process, then dump scene facts for the scorer.

Invoked by the scorer as a subprocess (one fresh Blender-as-a-module process per attempt):

    python bpy_harness.py <candidate.py> --workdir DIR --facts facts.json --frames 0,30,60

* cwd is set to DIR before the candidate runs; the candidate must write DIR/output.glb itself.
* The candidate runs with run_name="__main__" and the default startup scene (Cube/Light/Camera),
  exactly what `python candidate.py` with the bpy module would give it.
* After it returns, the harness records (same schema as hbprobe, see facts.py):
  per-frame world-space triangles of every evaluated mesh instance (depsgraph, modifiers/constraints
  applied), materials (Principled BSDF inputs), lights, the active camera per frame, armature bones
  (rest + posed head/tail per frame), and keyframe ranges. Geometry goes to facts.npz next to facts.json.
* Exit code 0 = candidate ran; 3 = candidate raised; the traceback is in facts.json["error"].
"""

import argparse
import json
import os
import runpy
import sys
import time
import traceback


def _candidate_traceback(e, candidate):
    """Traceback without the harness/runpy frames, with the script shown as `script.py`."""
    te = traceback.TracebackException.from_exception(e)
    keep = [f for f in te.stack
            if not (f.filename.endswith(("runpy.py", "bpy_harness.py")) or f.filename.startswith("<frozen runpy"))]
    te.stack = traceback.StackSummary.from_list(keep[-8:])
    return "".join(te.format()).replace(candidate, "script.py")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("candidate")
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--facts", required=True)
    ap.add_argument("--frames", default="0")
    args = ap.parse_args()

    candidate = os.path.abspath(args.candidate)
    facts_path = os.path.abspath(args.facts)
    frames = [float(x) for x in args.frames.split(",") if x.strip()]
    os.makedirs(args.workdir, exist_ok=True)
    os.chdir(args.workdir)

    t0 = time.perf_counter()
    import bpy  # noqa: F401  (import cost is reported separately from the script's own run time)
    import_ms = (time.perf_counter() - t0) * 1000.0

    err = None
    t1 = time.perf_counter()
    saved_argv = sys.argv
    sys.argv = [candidate]
    try:
        runpy.run_path(candidate, run_name="__main__")
    except SystemExit as e:  # a script calling sys.exit(0) has still "run"
        if e.code not in (None, 0):
            err = f"SystemExit({e.code})"
    except BaseException as e:  # noqa: BLE001 - any failure of the candidate is data, not a harness crash
        err = _candidate_traceback(e, candidate)
    finally:
        sys.argv = saved_argv
    run_ms = (time.perf_counter() - t1) * 1000.0

    facts = {"ok": err is None, "tool": "bpy", "error": err, "import_ms": import_ms, "run_ms": run_ms}
    try:
        geom = dump_facts(facts, frames)
    except BaseException:  # noqa: BLE001
        facts["dump_error"] = traceback.format_exc(limit=8)
        geom = {}
    import numpy as np

    np.savez_compressed(os.path.splitext(facts_path)[0] + ".npz", **geom)
    with open(facts_path, "w") as f:
        json.dump(facts, f)
    sys.exit(0 if err is None else 3)


def _principled(mat):
    nt = getattr(mat, "node_tree", None)
    if nt is None:
        return None
    out = [n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"]
    # Prefer the BSDF that actually feeds the active output.
    if out:
        link = next((l for l in nt.links if l.to_node == out[0] and l.to_socket.name == "Surface"), None)
        if link is not None and link.from_node.type == "BSDF_PRINCIPLED":
            return link.from_node
    for n in nt.nodes:
        if n.type == "BSDF_PRINCIPLED":
            return n
    return None


def _material_facts(mat):
    d = {"name": mat.name}
    p = _principled(mat)

    def inp(name, default=None):
        if p is None or name not in p.inputs:
            return default, False
        s = p.inputs[name]
        v = s.default_value
        try:
            v = list(v)[:3]
        except TypeError:
            v = float(v)
        return v, bool(s.is_linked)

    if p is None:
        d.update(base_color=list(mat.diffuse_color)[:3], metallic=float(mat.metallic), roughness=float(mat.roughness),
                 ior=1.5, transmission=0.0, clearcoat=0.0, emission=[0, 0, 0], emission_strength=0.0, alpha=1.0,
                 principled=False)
        return d
    linked = []
    for key, name in [("base_color", "Base Color"), ("metallic", "Metallic"), ("roughness", "Roughness"),
                      ("ior", "IOR"), ("transmission", "Transmission Weight"), ("clearcoat", "Coat Weight"),
                      ("emission", "Emission Color"), ("emission_strength", "Emission Strength"), ("alpha", "Alpha")]:
        v, is_linked = inp(name)
        d[key] = v
        if is_linked:
            linked.append(key)
    d["linked"] = linked
    d["principled"] = True
    return d


def _fcurves_of(id_block):
    """All F-curves of an ID's active action (Blender 5.x slotted actions and legacy actions)."""
    ad = getattr(id_block, "animation_data", None)
    if ad is None or ad.action is None:
        return []
    act = ad.action
    if hasattr(act, "fcurves"):
        try:
            return list(act.fcurves)
        except Exception:  # noqa: BLE001
            pass
    try:
        from bpy_extras import anim_utils

        cb = anim_utils.action_get_channelbag_for_slot(act, ad.action_slot)
        return list(cb.fcurves) if cb is not None else []
    except Exception:  # noqa: BLE001
        out = []
        for layer in getattr(act, "layers", []):
            for strip in layer.strips:
                for cb in getattr(strip, "channelbags", []):
                    out.extend(cb.fcurves)
        return out


def dump_facts(facts, frames):
    import bpy
    import numpy as np
    from mathutils import Vector

    scene = bpy.context.scene
    facts["timeline"] = {"fps": scene.render.fps / (scene.render.fps_base or 1.0),
                         "start": scene.frame_start, "end": scene.frame_end}
    facts["glb_exists"] = os.path.exists("output.glb")

    objects, materials, lights, rigs, tracks = [], {}, [], [], []
    for ob in scene.objects:
        rec = {"id": ob.name, "type": ob.type, "parent": ob.parent.name if ob.parent else None,
               "bone": ob.parent_bone if ob.parent_type == "BONE" else None,
               "visible": bool(ob.visible_get()) if hasattr(ob, "visible_get") else True,
               "hide_render": bool(ob.hide_render)}
        if ob.type == "MESH":
            mats = [s.material for s in ob.material_slots if s.material is not None]
            rec["material"] = mats[0].name if mats else None
            rec["materials"] = [m.name for m in mats]
            for m in mats:
                if m.name not in materials:
                    materials[m.name] = _material_facts(m)
            rec["modifiers"] = [m.type for m in ob.modifiers]
        objects.append(rec)
        fcs = _fcurves_of(ob)
        if fcs:
            ks = [k.co[0] for fc in fcs for k in fc.keyframe_points]
            tracks.append({"target": ob.name, "channel": sorted({fc.data_path for fc in fcs}),
                           "n_keys": len(ks), "frames": [min(ks), max(ks)] if ks else [0, 0]})
        if ob.type == "LIGHT":
            L = ob.data
            mw = ob.matrix_world
            d = (mw.to_3x3() @ Vector((0, 0, -1))).normalized()
            rec_l = {"id": ob.name, "type": L.type, "energy": float(L.energy), "color": list(L.color),
                     "position": list(mw.translation), "direction": list(d)}
            if L.type == "AREA":
                rec_l["size"] = [float(L.size), float(L.size_y if L.shape in {"RECTANGLE", "ELLIPSE"} else L.size)]
            if L.type == "SPOT":
                rec_l["spot_deg"] = float(L.spot_size) * 57.29577951308232
            lights.append(rec_l)
        if ob.type == "ARMATURE":
            mw = ob.matrix_world
            rigs.append({"id": ob.name, "bones": [
                {"name": b.name, "parent": b.parent.name if b.parent else None,
                 "head": list(mw @ b.head_local), "tail": list(mw @ b.tail_local)} for b in ob.data.bones],
                "constraints": sorted({c.type for pb in ob.pose.bones for c in pb.constraints})})
    facts.update(objects=objects, materials=materials, lights=lights, rigs=rigs, tracks=tracks)
    facts["active_camera"] = scene.camera.name if scene.camera else None

    geom = {}
    frames_out = []
    for fi, f in enumerate(frames):
        scene.frame_set(int(f), subframe=float(f) - int(f))
        dg = bpy.context.evaluated_depsgraph_get()
        inst_names = []
        k = 0
        for inst in dg.object_instances:
            ob = inst.object
            if ob.type not in {"MESH", "CURVE", "SURFACE", "FONT", "META"}:
                continue
            try:
                me = ob.to_mesh()
            except RuntimeError:
                continue
            if me is None:
                continue
            try:
                me.calc_loop_triangles()
                nv, nt = len(me.vertices), len(me.loop_triangles)
                if nv and nt:
                    co = np.empty(nv * 3, dtype=np.float64)
                    me.vertices.foreach_get("co", co)
                    tri = np.empty(nt * 3, dtype=np.int64)
                    me.loop_triangles.foreach_get("vertices", tri)
                    M = np.array(inst.matrix_world, dtype=np.float64)
                    V = co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
                    geom[f"f{fi}_{k}_V"] = V.astype(np.float32)
                    geom[f"f{fi}_{k}_F"] = tri.reshape(-1, 3).astype(np.int32)
                    name = (inst.parent.name + "/" if inst.is_instance and inst.parent else "") + ob.name
                    inst_names.append(name)
                    k += 1
            finally:
                ob.to_mesh_clear()
        bones = {}
        for ob in scene.objects:
            if ob.type == "ARMATURE":
                ev = ob.evaluated_get(dg)
                mw = ev.matrix_world
                for pb in ev.pose.bones:
                    bones[f"{ob.name}/{pb.name}"] = {"head": list(mw @ pb.head), "tail": list(mw @ pb.tail)}
        cam = None
        if scene.camera is not None:
            ce = scene.camera.evaluated_get(dg)
            mw = ce.matrix_world
            fwd = (mw.to_3x3() @ Vector((0, 0, -1))).normalized()
            cam = {"id": scene.camera.name, "position": list(mw.translation), "forward": list(fwd),
                   "lens_mm": float(ce.data.lens) if ce.type == "CAMERA" else None}
        frames_out.append({"frame": f, "instances": inst_names, "bones": bones, "camera": cam})
    facts["frames"] = frames_out
    return geom


if __name__ == "__main__":
    main()
