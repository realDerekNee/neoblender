"""Diagnose remaining interface failures with matched physical scale and more samples."""
import argparse
from copy import deepcopy
from pathlib import Path

from paired import collect, prepare, run
from repeat import read
from scenes import UNITS
from interfaces import cases


def units(v, target):
    """Express a *frozen* scene in a different unit, with no new random draws."""
    v = deepcopy(v)
    scale = v["metres"] / UNITS[target]
    v.update(units=target, metres=UNITS[target])
    def lengths(seq):
        return [scale*x for x in seq]
    for ob in v["objects"].values():
        ob["vertices"] = [lengths(p) for p in ob["vertices"]]
    cam = v["camera"]
    for field in ("position", "target"):
        cam[field] = lengths(cam[field])
    if "dof_focus_dist" in cam:
        cam["dof_focus_dist"] *= scale
    if "travel" in v:
        v["travel"] *= scale
    for lamp in v["lights"]:
        shape = lamp["kind"]
        if shape["type"] != "sun":
            lamp["energy"] *= scale**2
            for field in ("position", "target", "size"):
                if field in shape:
                    shape[field] = lengths(shape[field])
            if "radius" in shape:
                shape["radius"] *= scale
    if "fog_density" in v["world"]:
        v["world"]["fog_density"] /= scale
    return v


def population(root):
    noise = read(root/"pilot"/"noise"/"recipes.json")
    retest = read(root/"pilot"/"retest"/"recipes.json")
    result = {}
    for name in ("r4604", "r6148", "r8887", "r9414", "r2982", "r2048", "r9386"):
        for target in UNITS:
            result[name+"_"+target] = units(retest[name], target)
    for name in ("r1516", "r1648", "r7813", "r8128", "r9768", "r9768_bare", "r9708"):
        result[name] = dict(retest[name], spp=16384)
    for name in ("r311", "r343", "r118"):
        result[name] = dict(noise[name], spp=8192)
    for name, v in cases().items():
        if name in ("front_117_78_71", "front_117_94_71", "front_117_94_100"):
            result[name] = dict(v, spp=32768)
        if name == "smooth_principled":
            result[name] = v
            result["smooth_world"] = dict(v, lights=[])
            result["smooth_point"] = dict(v, world=dict(v["world"], bg_color=[0.,0.,0.]))
    return result


def main(root, probes, check):
    path = root/"closeup"
    inputs = population(root)
    if not path.exists() and not check:
        prepare(path, inputs)
        run(path, probes)
    else:
        if inputs != read(path/"recipes.json"):
            raise ValueError("different close-up input")
        if not check:
            run(path, probes, cycles=False)
    for b in probes:
        scores = collect(path, inputs, b, save=not check, relocated=check)
        if check and scores != read(path/b/"scores.json"):
            raise ValueError("different scores")
        for k, r in scores.items():
            print(b, k, *(round(r[f], 4) for f in ("delta_pct", "nrmse_pct", "neo_half_error_pct",
                                                  "cycles_half_error_pct", "neo", "cycles")))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--probes", nargs="+", default=["balanced", "shortgap"])
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    main(args.root, args.probes, args.check)
