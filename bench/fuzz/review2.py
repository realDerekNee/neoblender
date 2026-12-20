"""Offline verification and reporting of the second differential-render campaign."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import shutil
import statistics

from paired import HERE, accept, collect, digest
from cohort import followup, group, REDUCED
from fixtures_fuzz import check_regressions
from fuzz_figures import CAPTIONS, sheet
import closeup
import interfaces
import portcheck
from reduce import choose, enumerate_cases
from repeat import read
import summarize
from verify import verify_digest

PROBES = ("split", "layers", "recovered", "balanced", "shortgap")


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def matched(rows, names):
    v = [rows[k] for k in names]
    passed = sum(group(r) == "pass" for r in v)
    valid = [r for r in v if not r.get("invalid")]
    def median(key):
        return statistics.median(abs(r[key]) for r in valid) if valid else None
    return dict(n=len(v), both=passed, energy=sum(r["passed"] for r in v),
                spatial=sum(r["spatial_passed"] for r in v), black=len(v)-len(valid),
                median_nrmse=median("nrmse_pct"), median_energy=median("delta_pct"),
                stronger=sum(group(r) == "strong" for r in v))


def checked(folder, probes, versions):
    if (folder/"reference.sha").read_text() != digest(HERE/"reference.py"):
        raise ValueError(f"changed Cycles source {folder}")
    recipes = read(folder/"recipes.json")
    result = {}
    for name in probes:
        info = read(folder/name/"source.json")
        if (info["device"] != "metal" or info["env"] !=
                {"NB_PHYSICS_REFERENCE":"1", "NB_RENDER_CORE":"1", "NB_WAVEFRONT":"1"}):
            raise ValueError(f"unexpected settings {folder}/{name}")
        if versions.setdefault(name, info) != info:
            raise ValueError(f"mixed probes {name}")
        scores = collect(folder, recipes, name, save=False, relocated=True)
        if scores != read(folder/name/"scores.json"):
            raise ValueError(f"score drift {folder}/{name}")
        result[name] = scores
    return result


def details(label, rows):
    first = next(iter(rows.values()))
    for k in first:
        out = dict(dataset=label, case=k, node=first[k]["node"])
        for b, scores in rows.items():
            r = scores[k]
            out[b+"_status"] = group(r)
            for key in ("delta_pct", "nrmse_pct", "neo_half_error_pct", "cycles_half_error_pct"):
                out[b+"_"+key] = r.get(key)
        yield out


def controls(base, out, versions):
    result = []
    rows = []
    for label in ("noise", "retest", "regression", "extra", "interfaces"):
        path = base/"pilot"/label if label != "interfaces" else base/label
        data = checked(path, PROBES, versions)
        rows.extend(details(label, data))
        d = data["split"]
        groups = {label:list(d)}
        if label == "interfaces":
            if read(path/"recipes.json") != interfaces.cases():
                raise ValueError("changed interfaces")
            for stem in ("front", "back", "coat", "smooth"):
                groups[stem] = [k for k in d if k.startswith(stem)]
        if label == "retest":
            groups["coat-on"] = [k[:-5] for k in d if k.endswith("_bare")]
            groups["coat-off"] = [k+"_bare" for k in groups["coat-on"]]
            groups["hard"] = [k for k in d if k.startswith("r") and not k.endswith("_bare")]
            if len(groups["hard"]) != 140 or len(groups["coat-on"]) != 56:
                raise ValueError("incomplete retests")
            recipes = read(path/"recipes.json")
            for k in groups["coat-on"]:
                twin = json.loads(json.dumps(recipes[k]))
                twin["objects"]["hero"]["material"]["clearcoat"] = 0.
                if twin != recipes[k+"_bare"]:
                    raise ValueError(f"other variables changed: {k}")
            for node in sorted({d[k]["node"] for k in groups["hard"]}):
                groups["hard/"+node] = [k for k in groups["hard"] if d[k]["node"] == node]
        if label == "regression":
            check_regressions(data["shortgap"], CAPTIONS)
        if label == "noise":
            required = ["glass_front", "glass_back", "alloy", "alloy_white"]
            check_regressions({k:data["shortgap"][k] for k in required}, required)
        for name, subset in groups.items():
            for b, scores in data.items():
                result.append(dict(dataset=name, version=b, **matched(scores, subset)))
    write(out/"controls.csv", result)
    write(out/"cases.csv", rows)
    (out/"versions.json").write_text(json.dumps(versions, indent=1))
    common = base/"common-shortgap"
    rec = read(common/"manifest.json")[0]
    if rec["revision"] != versions["shortgap"]["commit"]:
        raise ValueError("wrong revision for common controls")
    dest = out/"common"
    shutil.copytree(common, dest, dirs_exist_ok=True)
    print("common gate", accept.report(dest, rec))


def diagnostics(base, out, versions):
    path = base/"closeup"
    if read(path/"recipes.json") != closeup.population(base):
        raise ValueError("changed physical scale inputs")
    data = checked(path, ["balanced", "shortgap"], versions)
    write(out/"closeup.csv", list(details("closeup", data)))
    path = base/"followup"
    data = checked(path, ["split", "shortgap"], versions)
    chosen, population = followup(base/"previous")
    if chosen != read(path/"recipes.json") or population != read(path/"population.json"):
        raise ValueError("changed follow-up")
    print("previous", Counter(population.values()))
    subsets = defaultdict(list)
    for k in chosen:
        if k.endswith("_clear"):
            subsets["fog-off"].append(k)
        else:
            subsets["resampled"].append(k)
            subsets["resampled/"+data["split"][k]["node"]].append(k)
    summary = [dict(dataset=k, version=b, **matched(d, v))
               for k, v in subsets.items() for b, d in data.items()]
    write(out/"diagnostics.csv", summary)
    write(out/"followup.csv", list(details("followup", data)))
    path = base/"reduced"
    data = checked(path, ["split", "shortgap"], versions)
    sources = read(base/"pilot"/"retest"/"recipes.json")
    jobs, groups = enumerate_cases({k:sources[k] for k in REDUCED}, 9)
    if jobs != read(path/"recipes.json") or json.loads(json.dumps(groups)) != read(path/"groups.json"):
        raise ValueError("changed reduction")
    actual = choose(path, "split", groups, data["split"], jobs, save=False)
    if json.loads(json.dumps(actual)) != read(path/"minimal.json"):
        raise ValueError("reduction mismatch")
    write(out/"reductions.csv", list(details("variants", data)))
    shutil.copyfile(path/"minimal.json", out/"minimal.json")


def campaign(base, out, name, n):
    args = argparse.Namespace(random=base/name, sss=None, expect=n, out=out/name,
                              before="split", after="shortgap", quick=False, relocated=True)
    summarize.main(args)
    return read(out/name/"revisions.json")


def ports(base, out):
    table = read(portcheck.MANIFEST)
    root = base/"port-pairs"
    portcheck.measure(list(table), table, root, True)
    rows = []
    for key in table:
        b = portcheck.name(key)
        pair = {q:read(root/key/q/"scores.json") for q in ["before", b]}
        for k, r in pair["before"].items():
            after = pair[b][k]
            rows.append(dict(port=key, commit=table[key]["commit"], case=k,
                             before_delta_pct=r.get("delta_pct"), before_nrmse_pct=r.get("nrmse_pct"),
                             after_delta_pct=after.get("delta_pct"), after_nrmse_pct=after.get("nrmse_pct"),
                             before=group(r), after=group(after)))
    write(out/"port-scores.csv", rows)
    names = {**CAPTIONS, "alloy":"Rough conductor|tinted furnace",
             "alloy_white":"Rough conductor|white furnace"}
    for index, keys in enumerate([list(names)[:6], list(names)[6:11], list(names)[11:]], 1):
        sheet(root/"all", out/f"ports-{index}.png", "before", "portall",
              {k:names[k] for k in keys}, "R1 ports together   /   controls and regressions")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--count", type=int, default=12000)
    p.add_argument("--only", nargs="+", choices=["previous", "hold", "open", "independent", "ports", "controls", "diagnostics"])
    args = p.parse_args()
    base, out = args.base, args.out
    if (base/"SHA256SUMS").exists():
        verify_digest(base)
    out.mkdir(exist_ok=True, parents=True)
    versions = {}
    for name, n in [("previous",10000), ("hold",192), ("open",args.count), ("independent",512)]:
        if not args.only or name in args.only:
            for key, val in campaign(base, out, name, n).items():
                if versions.setdefault(key, val) != val:
                    raise ValueError("mixed campaign versions")
    for name, check in [("controls",controls), ("diagnostics",diagnostics)]:
        if not args.only or name in args.only:
            check(base, out, versions)
    if not args.only or "ports" in args.only:
        ports(base, out)
    print("Reproduced the selected metrics. Check the common gate separately.")


if __name__ == "__main__":
    main()
