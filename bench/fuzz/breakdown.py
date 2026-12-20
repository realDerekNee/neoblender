"""Summarize R2 by sampling regime and separate gate changes from noise diagnostics."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
from statistics import median

from review2 import write


def population(path):
    with path.open() as stream:
        for r in csv.DictReader(stream):
            for key in ("before", "after"):
                status = r[key+"_status"]
                if not status:
                    raise ValueError(f"unpaired draw {r['index']}")
                if status == "black":
                    blind = float(r[key+"_neo"]) == float(r[key+"_cycles"]) == 0.
                    reason = "black-both" if blind else "black-one"
                else:
                    for f in ("delta", "noise", "nrmse"):
                        r[key+"_"+f] = float(r[key+"_"+f])
                    if status == "pass":
                        reason = "pass"
                    elif r[key+"_nrmse"] <= 1.6*r[key+"_noise"]:
                        reason = "resample"
                    else:
                        reason = "strong"
                r[key] = reason
            yield r


def stats(dataset, name, rows):
    def paired(a, b):
        return sum((r["before"] == "pass") == a and (r["after"] == "pass") == b for r in rows)
    out = dict(dataset=dataset, subset=name, total=len(rows), gained=paired(False, True),
               lost=paired(True, False), stayed=paired(True, True), still_failed=paired(False, False))
    for k in ("before", "after"):
        valid = [r for r in rows if r[k+"_status"] != "black"]
        for reason in ("pass", "strong", "resample", "black-both", "black-one"):
            out[k+"_"+reason] = sum(r[k] == reason for r in rows)
        out[k+"_energy"] = sum(abs(r[k+"_delta"]) <= 2. for r in valid)
        out[k+"_spatial"] = sum(r[k+"_nrmse"] <= 6. for r in valid)
        for f in ("delta","noise","nrmse"):
            out[k+"_median_abs_"+f] = median(abs(r[k+"_"+f]) for r in valid) if valid else None
    return out


def process(name, source):
    groups = defaultdict(list)
    for r in population(source/"draws.csv"):
        groups["all"].append(r)
        if r["family"] != "studio":
            groups["directed"].append(r)
            continue
        groups["studio"].append(r)
        node = r["node"]
        groups["node/"+node].append(r)
        groups["original/"+r["before"]].append(r)
        if node != "sss":
            groups["free-ex-sss"].append(r)
            groups["free-ex-sss/"+r["before"]].append(r)
            groups["free-ex-sss/"+r["before"]+"/"+node].append(r)
        if node in ("coat", "metal", "glass", "transmission", "principled"):
            rough = float(r["roughness"])
            band = "smooth" if rough == 0. else "rough" if rough >= .78 else "other"
            groups["finish/"+node+"/"+band].append(r)
    return [stats(name, label, items) for label, items in sorted(groups.items())]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("review", type=Path)
    p.add_argument("--datasets", nargs="+", default=["previous","open","hold","independent"])
    args = p.parse_args()
    rows = [r for name in args.datasets for r in process(name, args.review/name)]
    write(args.review/"breakdown.csv", rows)
    for r in rows:
        if r["subset"] in ("all", "studio", "free-ex-sss", "free-ex-sss/strong"):
            print(*(r[k] for k in ("dataset", "subset", "total", "before_pass", "after_pass",
                                   "gained", "lost", "after_strong", "after_resample", "after_black-both")))
