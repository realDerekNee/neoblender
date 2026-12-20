"""Rank high-sample residuals. Keep the independent draw and selected retests separate."""
import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path

from breakdown import population
from review2 import write
from summarize import tags
from repeat import read


def joined(base, report):
    src = read(base/"confirmed/recipes.json")
    with (report/"confirmed.csv").open() as f:
        for r in csv.DictReader(f):
            recipe = src[r["case"]]
            if r["case"] != f'{r["dataset"]}_r{recipe["index"]}' or recipe["spp"] != 1024:
                raise ValueError("invalid selected case")
            yield dict(tags(recipe), panel=r["dataset"], case=r["case"], reason=r["reason"],
                       before64=r["before64"], after64=r["after64"],
                       before=r["split_status"], after=r["shortgap_status"],
                       delta=r["shortgap_delta_pct"], nrmse=r["shortgap_nrmse_pct"],
                       old_delta=r["split_delta_pct"], old_nrmse=r["split_nrmse_pct"])
    for r in population(report/"independent/draws.csv"):
        if int(r["spp"]) != 1024 or int(r["seed"]) != 7124803:
            raise ValueError("invalid independent draw")
        yield dict({k:r[k] for k in ("index","family","unit","shape","seed","node","roughness",
                                     "side","lights","fog","hdri","dof","motion","alpha")},
                   panel="independent", case="r"+r["index"], reason="independent",
                   before64="", after64="", before=r["before"], after=r["after"],
                   delta=r["after_delta"], nrmse=r["after_nrmse"],
                   old_delta=r["before_delta"], old_nrmse=r["before_nrmse"])


def priority(r):
    if r["after"] == "black-one":
        return 0
    if r["after"] == "strong":
        return 1 if r["before"] == "pass" else 2
    return 3 if r["after"] == "resample" else 4


def main(base, report):
    rows = list(joined(base, report))
    if len({(r["panel"],r["case"]) for r in rows}) != len(rows):
        raise ValueError("duplicate result")
    if len(rows) != 512+len(read(base/"confirmed/recipes.json")):
        raise ValueError("incomplete follow-up")
    groups = defaultdict(list)
    for r in rows:
        groups[(r["panel"], "all")].append(r)
        groups[(r["panel"], "node/"+r["node"])].append(r)
        if r["panel"] != "independent":
            groups[(r["panel"], "selected/"+r["reason"])].append(r)
            groups[(r["panel"], "screen/"+r["after64"])].append(r)
    overview = []
    for (panel, label), group in sorted(groups.items()):
        item = dict(panel=panel, subset=label, n=len(group))
        for key in ("before", "after"):
            counts = Counter(r[key] for r in group)
            for why in ("pass", "resample", "strong", "black-both", "black-one"):
                item[key+"_"+why] = counts[why]
        item["gained"] = sum(r["before"] != "pass" and r["after"] == "pass" for r in group)
        item["lost"] = sum(r["before"] == "pass" and r["after"] != "pass" for r in group)
        item["lost_strong"] = sum(priority(r) == 1 for r in group)
        overview.append(item)
        if label in ("all", "selected/lost", "screen/strong"):
            print(panel, label, *(item[k] for k in ["n","before_pass","after_pass","before_strong",
                  "after_strong","after_resample","gained","lost","lost_strong"]))
    issues = [dict(priority=priority(r), **r) for r in rows if r["after"] != "pass"]
    issues.sort(key=lambda r:(r["priority"], -float(r["nrmse"] or 0)))
    write(report/"high.csv", overview)
    write(report/"residuals.csv", issues)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("report", type=Path)
    args = p.parse_args()
    main(args.base, args.report)
