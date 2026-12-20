"""Separate entry, exit and closed rough glass without changing the main screen."""
import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np

import interfaces
from paired import prepare, run
from repeat import read
from review2 import checked, details, matched, write

# Fixed follow-ups on the independent panel. Selected using the intermediate
# build. Do not include these in the score for independent draws.
SELECTED = (4, 26, 43, 137, 145, 146, 246, 339, 450, 462)


def camera_faces(recipe):
    """Remove back-facing faces of convex meshes, viewed from the lens centre."""
    v = deepcopy(recipe)
    hero = v["objects"]["hero"]
    points = np.array(hero["vertices"], dtype=float)
    eye = np.array(v["camera"]["position"])
    kept = []
    for face in hero["faces"]:
        a, b, c = points[face]
        if np.dot(np.cross(b-a, c-a), eye-a) > 0:
            kept.append(face)
    if not kept or kept == hero["faces"]:
        raise ValueError("expected outward-oriented closed mesh")
    hero["faces"] = kept
    return v


def variants(source):
    result = {}
    for name, outside in interfaces.cases().items():
        if "_94_" in name and name.startswith(("front_", "back_")):
            inside = deepcopy(outside)
            hero = inside["objects"]["hero"]
            hero["faces"] = [f[::-1] for f in hero["faces"]]
            result["exit_"+name] = inside
    for index in SELECTED:
        name = f"r{index}"
        v = dict(source[name], spp=4096)
        if v["objects"]["hero"]["node"] != "glass" or v["campaign"] != 7124803:
            raise ValueError("different random glass draw")
        result["closed_"+name] = v
        result["open_"+name] = camera_faces(v)
        smooth = deepcopy(v)
        smooth["objects"]["hero"]["material"]["roughness"] = .24
        result["control_"+name] = smooth
    return result


def main(base, out, check):
    path = base/"boundary"
    recipes = variants(read(base/"independent/shard-000000/recipes.json"))
    probes = ["split", "shortgap"]
    if not check:
        prepare(path, recipes)
        run(path, probes)
        from paired import collect
        for b in probes:
            collect(path, recipes, b)
    if read(path/"recipes.json") != recipes:
        raise ValueError("changed boundary controls")
    actors = {b:read(base/"open/shard-000000"/b/"source.json") for b in probes}
    a = checked(base/"interfaces", probes, actors)
    b = checked(path, probes, actors)
    rows = {k:{**{"enter_"+n:v for n,v in a[k].items() if "exit_"+n in recipes}, **b[k]} for k in probes}
    out.mkdir(parents=True, exist_ok=True)
    write(out/"boundary.csv", list(details("boundary", rows)))
    for label in ("enter_front", "enter_back", "exit_front", "exit_back", "closed", "open", "control"):
        for probe, scores in rows.items():
            print(label, probe, matched(scores, [k for k in scores if k.startswith(label+"_")]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    main(args.base, args.out, args.check)
