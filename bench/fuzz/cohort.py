"""Frozen 10k replay, independently selected variance sample and fog ablations.

The variance cohort is a simple random sample without replacement from *all*
low-SNR failures of the original comparable random population, selected on
the old probe alone. Do not promote the high-spp follow-up to a 64-spp pass.
"""
import argparse
import collections
import json
import math
from pathlib import Path
import random

from paired import collect, prepare, render_batch, run
from repeat import import_pair, read, repeat
from summarize import summary
from reduce import enumerate_cases, choose

REDUCED = ["r2048", "r3633", "r4604", "r4779", "r9386", "r7993", "r3152"]


def replay(source, out, after, batch):
    # Disjoint indices in pairs and walk. Give the SSS shards distinct names
    # to permit summarizing all ten thousand in one pass, both sides present.
    folders = sorted((source/"pairs").glob("shard-*")) + sorted((source/"walk").glob("shard-*"))
    for i in range(0, len(folders), batch):
        queue = []
        for j, src in enumerate(folders[i:i+batch], i):
            dest = out/f"shard-{j:06}"
            if not dest.exists():
                import_pair(src, dest)
            elif read(dest/"recipes.json") != read(src/"recipes.json"):
                raise ValueError("changed imports")
            queue.append(dest)
        repeat(queue, after)


def group(r):
    if summary(r) == "pass":
        return "pass"
    if r.get("invalid"):
        return "black-both" if r["neo"] == r["cycles"] == 0. else "black-one"
    noise = math.hypot(r["neo_half_error_pct"], r["cycles_half_error_pct"])
    return "resample" if r["nrmse_pct"] <= 1.6 * noise else "strong"


def followup(source, n=384, seed=1907, spp=1024):
    bins = collections.defaultdict(dict)
    population = {}
    for path in sorted(source.glob("shard-*")):
        recipes = read(path/"recipes.json")
        old = read(path/"split"/"scores.json")
        if set(old) != set(recipes):
            raise ValueError("incomplete source")
        for k, v in recipes.items():
            if v["family"] != "studio" or v["objects"]["hero"]["node"] == "sss":
                continue
            if k in population:
                raise ValueError(k)
            population[k] = group(old[k])
            bins[population[k]][k] = v
    choices = random.Random(seed).sample(sorted(bins["resample"]), n)
    selected = {k: dict(bins["resample"][k], spp=spp) for k in choices}
    for k, v in sorted(bins["black-both"].items()):
        # Drop only the world volume, retain the original sun and sky.
        if (not v["lights"] or not all(l["kind"]["type"] == "sun" for l in v["lights"])
                or v["world"].get("fog_density", 0.) <= 0):
            raise ValueError(f"not a fog/sun blackout: {k}")
        world = {f: x for f, x in v["world"].items() if not f.startswith("fog_")}
        selected[k+"_clear"] = dict(v, world=world)
    return selected, population


def check(source, out, after, check_only, n, reduced=None):
    recipes, population = followup(source/"pairs", n=n)
    print("baseline triage", collections.Counter(population.values()))
    probes = ["split", after]
    if check_only:
        if recipes != read(out/"recipes.json") or population != read(out/"population.json"):
            raise ValueError("changed follow-up selection")
    else:
        prepare(out, recipes)
        (out/"population.json").write_text(json.dumps(population))
        if reduced:
            sources = read(source/"retest"/"recipes.json")
            jobs, groups = enumerate_cases({k:sources[k] for k in REDUCED}, 9)
            prepare(reduced, jobs)
            (reduced/"groups.json").write_text(json.dumps(groups))
        with render_batch() as batch:
            run(out, probes, batch=batch)
            if reduced:
                run(reduced, probes, batch=batch)
        if reduced:
            scores = {b:collect(reduced, jobs, b) for b in probes}
            result = choose(reduced, probes[0], groups, scores[probes[0]], jobs)
            for k, r in result.items():
                print(k, r["status"], r.get("best"), r.get("removed"))
    for b in probes:
        rows = collect(out, recipes, b, save=not check_only, relocated=check_only)
        if check_only and read(out/b/"scores.json") != rows:
            raise ValueError(b)
        for clear in [False, True]:
            counts = collections.Counter(group(r) for k, r in rows.items() if k.endswith("_clear") == clear)
            print(b, "fog off" if clear else "resample", counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["replay", "followup", "verify"])
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("after")
    p.add_argument("--reduced", type=Path)
    p.add_argument("--batch", type=int, default=3)
    p.add_argument("--n", type=int, default=384)
    args = p.parse_args()
    if args.batch < 1 or args.n < 1:
        p.error("nonpositive batch or sample size")
    if args.action == "replay":
        replay(args.source, args.out, args.after, args.batch)
    else:
        check(args.source, args.out, args.after, args.action == "verify", args.n, args.reduced)
