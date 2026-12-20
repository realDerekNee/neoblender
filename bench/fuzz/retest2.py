"""Confirm strong residuals and every lost pass in both random populations."""
import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path

from cohort import group
from paired import collect, prepare, render_batch, run
from repeat import read
from review2 import details, matched, write


def selection(a, b):
    old, new = group(a), group(b)
    if new == "black-one" or old == "black-one":
        return "one-black"
    if old == "pass" and new != "pass":
        return "lost"
    if "strong" in (old, new):
        return "strong"
    return None


def draws(base, dataset, count, seed):
    indices = set()
    for path in sorted((base/dataset).glob("shard-*")):
        data = read(path/"recipes.json")
        a, b = (read(path/k/"scores.json") for k in ("split", "shortgap"))
        if data.keys() != a.keys() or data.keys() != b.keys():
            raise ValueError("incomplete screen")
        for name, recipe in data.items():
            i = recipe["index"]
            if (name != f"r{i}" or i in indices or (dataset == "open" and recipe["family"] != "studio")
                    or recipe["campaign"] != seed or recipe["spp"] != 64):
                raise ValueError("unexpected input")
            indices.add(i)
            if recipe["family"] == "studio":
                yield name, recipe, a[name], b[name]
    if indices != set(range(count)):
        raise ValueError("missing indices")


def subset(base, count):
    cases, labels = {}, {}
    for label, size, seed in (("previous", 10000, 61743), ("open", count, 20261220)):
        for name, recipe, a, b in draws(base, label, size, seed):
            reason = selection(a, b)
            if reason:
                key = f"{label}_{name}"
                labels[key] = dict(dataset=label, reason=reason, index=recipe["index"],
                                   before64=group(a), after64=group(b))
                cases[key] = dict(recipe, spp=1024)
    return cases, labels


def coat_cases(base):
    """On-only failures and an independent lost pass with matched ablations."""
    source = base/"pilot/retest"
    recipes = read(source/"recipes.json")
    scores = read(source/"shortgap/scores.json")
    cases = {}
    for k in scores:
        if (k+"_bare" in scores and group(scores[k]) != "pass"
                and group(scores[k+"_bare"]) == "pass"):
            # One pair was already checked at 16k in closeup.py.
            n = 65536 if k in read(base/"closeup/recipes.json") else 16384
            for q in (k, k+"_bare"):
                cases[q] = dict(recipes[q], spp=n)
    src = read(base/"independent/shard-000000/recipes.json")["r431"]
    if src["campaign"] != 7124803 or src["objects"]["hero"]["node"] != "coat":
        raise ValueError("changed independent draw")
    cases["ind431"] = dict(src, spp=8192)
    for tag, key, value in (("bare", "clearcoat", 0.), ("opaque", "alpha", 1.), ("rough", "roughness", .24)):
        v = deepcopy(cases["ind431"])
        v["objects"]["hero"]["material"][key] = value
        cases["ind431_"+tag] = v
    v = deepcopy(cases["ind431"])
    v["world"] = {k:x for k,x in v["world"].items() if not k.startswith("fog_")}
    cases["ind431_clear"] = v
    return cases


def main(base, report, count, check, coat=False, facet=False):
    cases, labels = subset(base, count)
    print("selected", Counter((v["dataset"], v["reason"]) for v in labels.values()))
    path = base/"confirmed"
    probes = ["split", "shortgap"]
    extra = coat_cases(base) if coat else {}
    tail = base/"coat-tail"
    if facet:
        import flux
        centre = flux.centre_cases()
    if not check:
        prepare(path, cases)
        (path/"labels.json").write_text(json.dumps(labels))
        with render_batch() as batch:
            if facet:
                prepare(base/"facet", centre)
                run(base/"facet", probes, batch=batch)
            run(path, probes, batch=batch)
            if extra:
                prepare(tail, extra)
                run(tail, probes, batch=batch)
    elif cases != read(path/"recipes.json") or labels != read(path/"labels.json"):
        raise ValueError("different retest inputs")
    data = {}
    for b in probes:
        if any(read(path/b/"source.json") != read(base/group_name/"shard-000000"/b/"source.json")
               for group_name in ("open", "previous")):
            raise ValueError("different probe")
        rows = collect(path, cases, b, save=not check, relocated=check)
        if check and rows != read(path/b/"scores.json"):
            raise ValueError("different scores")
        data[b] = rows
        print(b, matched(rows, rows))
    report.mkdir(parents=True, exist_ok=True)
    if facet:
        if not check:
            for b in probes:
                collect(base/"facet", centre, b)
        flux.main(base, report, True, centre=True)
    write(report/"confirmed.csv", [dict(row, **labels[row["case"]])
                                   for row in details("confirmed", data)])
    if extra:
        if read(tail/"recipes.json") != extra:
            raise ValueError("mismatched coat follow-up")
        panel = {}
        for b in probes:
            if read(tail/b/"source.json") != read(path/b/"source.json"):
                raise ValueError("different coat probe")
            panel[b] = collect(tail, extra, b, save=not check, relocated=check)
            if check and panel[b] != read(tail/b/"scores.json"):
                raise ValueError("different coat scores")
        write(report/"coat-tail.csv", [dict(row, spp=extra[row["case"]]["spp"])
                                       for row in details("coat-tail", panel)])
    print("confirmed status", Counter((labels[k]["dataset"], labels[k]["reason"], group(data["split"][k]), group(data["shortgap"][k]))
                                      for k in cases))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--count", type=int, default=12000)
    p.add_argument("--check", action="store_true")
    p.add_argument("--coat", action="store_true", help="also increase the budget for on-only failures")
    p.add_argument("--facet", action="store_true", help="also measure one-facet transmission in this lease")
    args = p.parse_args()
    main(args.root, args.report, args.count, args.check, args.coat, args.facet)
