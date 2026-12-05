"""Unified scene facts for both tools.

hb  : JSON from hbprobe (local meshes + per-frame world matrices / skinned positions).
bpy : JSON + .npz from bpy_harness (per-frame world-space triangles of evaluated instances).

Exposes the same view for both: per-frame mesh soups [(name, V, F)], per-object material dicts,
normalized lights (type, position, direction, energy), the active camera per frame (position,
forward, lens), posed bones per frame (head, tail), keyframed tracks and the timeline.
"""

import json
import os

import numpy as np


def _norm(v):
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


class Facts:
    def __init__(self):
        self.ok = False
        self.error = None
        self.tool = None
        self.timeline = {}
        self.frames = []        # list of dict(frame, meshes=[(name,V,F)], bones={}, camera={})
        self.obj_material = {}  # mesh object name -> material dict
        self.lights = []
        self.rigs = []
        self.tracks = []
        self.raw = {}

    def frame(self, f):
        for fr in self.frames:
            if abs(fr["frame"] - f) < 1e-6:
                return fr
        raise KeyError(f"frame {f} not sampled")

    def material_of(self, name):
        if name in self.obj_material:
            return self.obj_material[name]
        base = name.split("/")[-1]
        return self.obj_material.get(base)


def load_hb(path):
    d = json.load(open(path))
    fx = Facts()
    fx.tool = "hb"
    fx.raw = d
    fx.ok = bool(d.get("ok"))
    fx.error = d.get("error")
    if not fx.ok:
        return fx
    fx.timeline = d.get("timeline", {})
    # hbprobe world matrices already include the unit scale (units_to_m)
    meshes = {k: (np.array(v["p"], dtype=np.float64).reshape(-1, 3), np.array(v["i"], dtype=np.int64).reshape(-1, 3))
              for k, v in d["meshes"].items()}
    objs = {o["id"]: o for o in d["objects"]}
    mats = d.get("materials", {})
    for oid, o in objs.items():
        if o.get("visible", True):
            fx.obj_material[oid] = dict(mats.get(o["material"], {}), name=o["material"])
    for L in d.get("lights", []):
        rec = {"id": L["id"], "type": L["type"], "energy": L["energy"], "color": L.get("color")}
        if "position" in L:
            rec["position"] = np.array(L["position"])
        if L["type"] == "SUN":
            rec["direction"] = _norm(L["direction"])
        elif "target" in L:
            rec["direction"] = _norm(np.array(L["target"]) - np.array(L["position"]))
        fx.lights.append(rec)
    for fr in d.get("frames", []):
        soups = []
        for oid, m16 in fr["objects"].items():
            o = objs.get(oid)
            if o is None or o["mesh"] not in meshes:
                continue
            Vl, F = meshes[o["mesh"]]
            if oid in fr.get("skinned", {}):
                Vw = np.array(fr["skinned"][oid], dtype=np.float64).reshape(-1, 3)
            else:
                M = np.array(m16, dtype=np.float64).reshape(4, 4).T
                Vw = Vl @ M[:3, :3].T + M[:3, 3]
            soups.append((oid, Vw, F))
        cam = fr.get("camera") or {}
        camd = None
        if cam:
            p = np.array(cam["position"])
            camd = {"id": cam.get("id"), "position": p, "forward": _norm(np.array(cam["target"]) - p),
                    "lens_mm": cam.get("lens_mm")}
        bones = {k: (np.array(v["head"]), np.array(v["tail"])) for k, v in fr.get("bones", {}).items()}
        fx.frames.append({"frame": fr["frame"], "meshes": soups, "bones": bones, "camera": camd})
    fx.rigs = d.get("rigs", [])
    fx.tracks = d.get("tracks", [])
    fx.has_camera = bool(d.get("cameras"))
    return fx


def load_bpy(path):
    d = json.load(open(path))
    fx = Facts()
    fx.tool = "bpy"
    fx.raw = d
    fx.ok = bool(d.get("ok"))
    fx.error = d.get("error") or d.get("dump_error")
    fx.timeline = d.get("timeline", {})
    npz_path = os.path.splitext(path)[0] + ".npz"
    geom = np.load(npz_path) if os.path.exists(npz_path) else {}
    mats = d.get("materials", {})
    for o in d.get("objects", []):
        if o.get("type") == "MESH":
            m = mats.get(o.get("material")) if o.get("material") else None
            fx.obj_material[o["id"]] = dict(m, name=o.get("material")) if m else {"name": None}
    for L in d.get("lights", []):
        fx.lights.append({"id": L["id"], "type": L["type"], "energy": L["energy"], "color": L.get("color"),
                          "position": np.array(L["position"]), "direction": _norm(L["direction"])})
    for fi, fr in enumerate(d.get("frames", [])):
        soups = []
        for k, name in enumerate(fr.get("instances", [])):
            V = np.asarray(geom[f"f{fi}_{k}_V"], dtype=np.float64)
            F = np.asarray(geom[f"f{fi}_{k}_F"], dtype=np.int64)
            soups.append((name, V, F))
        cam = fr.get("camera")
        camd = None
        if cam:
            camd = {"id": cam.get("id"), "position": np.array(cam["position"]), "forward": _norm(cam["forward"]),
                    "lens_mm": cam.get("lens_mm")}
        bones = {k: (np.array(v["head"]), np.array(v["tail"])) for k, v in fr.get("bones", {}).items()}
        fx.frames.append({"frame": fr["frame"], "meshes": soups, "bones": bones, "camera": camd})
    fx.rigs = d.get("rigs", [])
    fx.tracks = d.get("tracks", [])
    fx.has_camera = d.get("active_camera") is not None
    return fx


def load(path, tool):
    return load_hb(path) if tool == "hb" else load_bpy(path)
