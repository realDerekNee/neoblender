"""Small pass/fail suite for the repaired R2 mechanisms and negative controls."""
import argparse
import json
from pathlib import Path

from fixtures_fuzz import check_regressions
from paired import HERE, collect, prepare, run
from repeat import read


def snapshot(root):
    cases = {}
    for folder, labels in [
        ("pilot/noise", ["glass_front", "glass_back", "alloy", "alloy_white"]),
        ("interfaces", ["coat_0_24", "coat_50_24", "coat_100_24", "coat_100_0", "smooth_glass"]),
        ("closeup", [name + "_" + unit for name in ["r4604", "r6148", "r8887", "r2982"]
                     for unit in ["meters", "millimeters"]]),
        ("pilot/retest", ["r3152", "r4779", "r3633", "r7993", "r7993_bare"]),
    ]:
        src = read(root/folder/"recipes.json")
        cases.update({k:dict(folder=folder, name=k, recipe=src[k]) for k in labels})
    path = root/"reduced"
    if (path/"minimal.json").exists():
        for k, r in read(path/"minimal.json").items():
            if k not in ("r3152", "r4779", "r3633", "r7993", "r9386", "r4604") or r["status"] != "minimal":
                continue
            name = r["best"]
            cases["min_"+k] = dict(folder="reduced", name=name, recipe=r["recipe"])
    return cases


def main(args):
    if args.export:
        args.fixture.write_text(json.dumps(snapshot(args.path), indent=1)+"\n")
    fixtures = read(args.fixture)
    if args.replay or args.export:
        # Verify against the original runs, including the exact frozen input.
        if snapshot(args.path) != fixtures:
            raise ValueError("changed fixture source")
        cache = {}
        for k, t in fixtures.items():
            folder = args.path/t["folder"]
            if folder not in cache:
                cache[folder] = collect(folder, read(folder/"recipes.json"), args.probes[-1],
                                        save=False, relocated=True)
            r = cache[folder][t["name"]]
            print(k, r["delta_pct"], r["nrmse_pct"])
            check_regressions({k:r}, [k])
        print("passed", len(fixtures))
        return
    data = {k:t["recipe"] for k, t in fixtures.items()}
    prepare(args.path, data)
    run(args.path, args.probes)
    for b in args.probes:
        scores = collect(args.path, data, b)
        for k, s in scores.items():
            print(b, k, s.get("delta_pct"), s.get("nrmse_pct"))
    check_regressions(scores, data)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("--probes", nargs="+", default=["split", "shortgap"])
    p.add_argument("--fixture", type=Path, default=HERE/"r2"/"regressions.json")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--export", action="store_true")
    group.add_argument("--replay", action="store_true")
    main(p.parse_args())
