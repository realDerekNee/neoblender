"""Reduce failing recipes by actually rendering subsets with the same seeds.

For n<=cap this enumerates every legal deletion set, even nonmonotone ones.
Above the cap, use a bounded deletion pass and report no minimality guarantee.
"""
import argparse
import copy
import itertools
import json
from pathlib import Path

from paired import collect, prepare, run, SEEDS, accept, np
from fixtures import mat


def features(v):
    for key, ob in v["objects"].items():
        yield "object", key
        if ob["material"].get("alpha", 1.) != 1:
            yield "alpha", key
        if ob.get("node", "diffuse") != "diffuse":
            yield "shader", key
    for light in v["lights"]:
        yield "light", light["id"]
    for field in ("pattern", "fog_density"):
        if field in v["world"]:
            yield "world", field
    if v["camera"].get("dof_fstop"):
        yield "camera", "dof"
    if "travel" in v:
        yield "camera", "motion"


def simplify(original, deletions):
    v = copy.deepcopy(original)
    for op, k in deletions:
        if op == "object":
            del v["objects"][k]
        elif op == "light":
            v["lights"] = [l for l in v["lights"] if l["id"] != k]
        elif op == "world":
            del v["world"][k]
            keys = ("fog_color","fog_anisotropy") if k == "fog_density" else ("hdri_rotation_deg",)
            for key in keys:
                v["world"].pop(key, None)
        elif op == "camera":
            if k == "motion":
                # Camera travel belongs to the whole shutter recipe. A single
                # frame, unlike the input recipe, has its camera shifted.
                del v["travel"]
            else:
                for key in ("dof_fstop", "dof_focus_dist"):
                    del v["camera"][key]
        elif k in v["objects"]:
            obj = v["objects"][k]
            if op == "alpha":
                obj["material"]["alpha"] = 1.
            elif op == "shader":
                m = obj["material"]
                v["objects"][k] = dict(vertices=obj["vertices"], faces=obj["faces"],
                                       material=mat(m["base_color"], alpha=m["alpha"]))
    if not v["objects"]:
        return None
    if not (v["lights"] or max(v["world"]["bg_color"]) or v["world"].get("pattern")
            or any(o["material"].get("emission_strength") for o in v["objects"].values())):
        return None
    return v


def variants(v, cap):
    ops = list(features(v))
    exhaustive = len(ops) <= cap
    masks = (itertools.chain.from_iterable(itertools.combinations(ops,n) for n in range(len(ops)+1))
             if exhaustive else [(), *[(op,) for op in ops], *[tuple(ops[i:]) for i in range(len(ops))]])
    seen = set()
    for mask in masks:
        recipe = simplify(v, mask)
        if recipe is None:
            continue
        fingerprint = json.dumps(recipe, sort_keys=True)
        if fingerprint not in seen:
            seen.add(fingerprint)
            yield recipe, mask, exhaustive


def residual(out, b, name, v):
    images = []
    for folder in (out/b, out):
        images.append(np.mean([accept.rgb(folder, f"{name}_{10007*i}_{seed}", v)
                               for seed in SEEDS for i in range(4 if "travel" in v else 1)], axis=0))
    return images[0]-images[1]


def signature(row):
    if "invalid" in row:
        return None
    noise = np.hypot(row["neo_half_error_pct"], row["cycles_half_error_pct"])
    if not row["passed"]:
        return "bright" if row["delta_pct"] > 0 else "dark"
    if not row["spatial_passed"] and row["nrmse_pct"] > 1.6*noise:
        return "spatial"
    return None


def choose(out, b, groups, scores, recipes, *, save=True):
    answer = {}
    for case, trials in groups.items():
        anchor = next(iter(trials))
        a = scores[anchor]
        kind = signature(a)
        if not kind:
            answer[case] = dict(status="unconfirmed", original=anchor)
            continue
        base = residual(out, b, anchor, recipes[anchor])
        ranked = []
        for name in trials:
            r = scores[name]
            if signature(r) != kind or r["nrmse_pct"] < .4*a["nrmse_pct"]:
                continue
            err = residual(out, b, name, recipes[name])
            cosine = np.vdot(err, base)/(np.linalg.norm(err)*np.linalg.norm(base))
            if cosine >= .72:
                ranked.append((len(list(features(recipes[name]))), -float(cosine), name))
        if not ranked:
            raise RuntimeError("original no longer reproduces")
        size, minus_cos, best = min(ranked)
        mask, exhaustive = trials[best]
        answer[case] = dict(status="minimal" if exhaustive else "bounded", original=anchor,
                            signature=kind, best=best, cosine=-minus_cos, trials=len(trials),
                            retained=size, removed=mask, recipe=recipes[best])
    if save:
        (out/"minimal.json").write_text(json.dumps(answer,indent=1))
    return answer


def enumerate_cases(recipes, cap):
    jobs, groups = {}, {}
    for label, v in recipes.items():
        groups[label] = {}
        for recipe, mask, complete in variants(v, cap):
            name = f"v{len(jobs)}"
            jobs[name] = recipe
            groups[label][name] = (mask, complete)
    return jobs, groups


def reduce(recipes, out, probes, cap=6):
    jobs, groups = enumerate_cases(recipes, cap)
    prepare(out, jobs)
    (out/"groups.json").write_text(json.dumps(groups))
    run(out, probes)
    scores = {b:collect(out, jobs, b) for b in probes}
    return choose(out, probes[0], groups, scores[probes[0]], jobs)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("shard", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--probes", nargs="+", default=["before"])
    p.add_argument("--cases", nargs="+")
    p.add_argument("--cap", type=int, default=6)
    p.add_argument("--width", type=int, default=24)
    p.add_argument("--spp", type=int, default=256)
    args = p.parse_args()
    rows = json.loads((args.shard/args.probes[0]/"scores.json").read_text())
    recipes = json.loads((args.shard/"recipes.json").read_text())
    targets = args.cases
    if not targets:
        chosen = {}
        for name, r in rows.items():
            if signature(r):
                key = r["family"] if r["family"] != "studio" else r["node"]
                prev = chosen.get(key)
                if not prev or rows[prev]["nrmse_pct"] < r["nrmse_pct"]:
                    chosen[key] = name
        targets = list(chosen.values())
    subset = {k:dict(recipes[k],w=args.width,h=args.width,spp=args.spp) for k in targets}
    if subset:
        for case, row in reduce(subset, args.out, args.probes, args.cap).items():
            print(case, row["status"], row.get("best"), row.get("removed"))
