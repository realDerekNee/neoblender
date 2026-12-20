"""Confirm strong residuals and every lost pass on the new random population."""
import argparse
from collections import Counter
import json
from pathlib import Path

from cohort import group
from paired import collect, prepare, run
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


def subset(base, count):
    cases, labels, indices = {}, {}, set()
    for path in sorted((base/"open").glob("shard-*")):
        data = read(path/"recipes.json")
        a, b = (read(path/k/"scores.json") for k in ("split", "balanced"))
        if data.keys() != a.keys() or data.keys() != b.keys():
            raise ValueError("incomplete screen")
        for name, recipe in data.items():
            i = recipe["index"]
            if (name != f"r{i}" or i in indices or recipe["family"] != "studio"
                    or recipe["campaign"] != 20261220 or recipe["spp"] != 64):
                raise ValueError("unexpected input")
            indices.add(i)
            reason = selection(a[name], b[name])
            if reason:
                labels[name] = reason
                cases[name] = dict(recipe, spp=1024)
    if indices != set(range(count)):
        raise ValueError("missing indices")
    return cases, labels


def main(base, report, count, check):
    cases, labels = subset(base, count)
    print("selected", Counter(labels.values()))
    path = base/"confirmed"
    probes = ["split", "balanced"]
    if not check:
        prepare(path, cases)
        (path/"labels.json").write_text(json.dumps(labels))
        run(path, probes)
    elif cases != read(path/"recipes.json") or labels != read(path/"labels.json"):
        raise ValueError("different retest inputs")
    data = {}
    for b in probes:
        if read(path/b/"source.json") != read(base/"open"/"shard-000000"/b/"source.json"):
            raise ValueError("different probe")
        rows = collect(path, cases, b, save=not check, relocated=check)
        if check and rows != read(path/b/"scores.json"):
            raise ValueError("different scores")
        data[b] = rows
        print(b, matched(rows, rows))
    report.mkdir(parents=True, exist_ok=True)
    write(report/"confirmed.csv", [dict(row, reason=labels[row["case"]])
                                   for row in details("new", data)])
    print("confirmed status", Counter((labels[k], group(data["split"][k]), group(data["balanced"][k]))
                                      for k in cases))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--count", type=int, default=12000)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    main(args.root, args.report, args.count, args.check)
