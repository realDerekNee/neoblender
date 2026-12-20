"""Compare both BSDF modes on the first 4000 screen's entire strong residual set."""
import argparse
from collections import Counter
from pathlib import Path

from cohort import group
from paired import collect, flags, prepare, render_batch, run
from repeat import read
from review2 import write
from review3 import load_panel


def select(root):
    # The input prefix was frozen before the remainder of the main campaign.
    # Later completed shards cannot add, remove or reorder any of these draws.
    high, _ = load_panel(root/"retry", "shortgap", completed_only=True)
    cases = {}
    for k in sorted(high, key=lambda k: high[k][0]["index"]):
        v, score = high[k]
        if v["index"] < 4000 and group(score) == "strong":
            if v["spp"] != 1024 or k != f'r{v["index"]}':
                raise ValueError("unexpected retry")
            cases[k] = v
    if len(cases) != 69:
        raise ValueError("expected all 69 strong residuals of the closed 4000-case panel")
    return cases, high


def schedule(root, probe, match, jobs):
    d = root/"transfer"
    if d.exists():
        raise FileExistsError(d)
    cases, _ = select(root)
    prepare(d, cases)
    # Fresh Cycles renders let us check repeatability against the first replay.
    run(d, [probe], batch=jobs, workers=3)
    run(d, [match], batch=jobs, cycles=False, cycles_bsdf=True)


def verify(root, out, probe, match, check):
    d = root/"transfer"
    cases, high = select(root)
    if read(d/"recipes.json") != cases:
        raise ValueError("changed residuals")
    before = {k: high[k][1] for k in cases}
    variants = {"original": before}
    hashes = set()
    for key, name, directional in (("reciprocal",probe,False), ("directional",match,True)):
        src = read(d/name/"source.json")
        hashes.add(src["binary"])
        if src["device"] != "metal" or src["env"] != flags("metal","physics",0,directional):
            raise ValueError("wrong probe or settings")
        r = collect(d, cases, name, save=not check, relocated=check, cycles_bsdf=directional)
        if check and r != read(d/name/"scores.json"):
            raise ValueError("changed scores")
        variants[key] = r
        print(key, Counter(map(group, r.values())))
    if len(hashes) != 1:
        raise ValueError("different kernels for BSDF control")
    # Check both seeds, every shutter stratum and every channel, not just means.
    files = {}
    for shard in sorted((root/"retry").glob("shard-*")):
        if (shard/"shortgap/scores.json").is_file():
            for k in cases.keys() & read(shard/"recipes.json").keys():
                files[k] = shard
    frames = Counter()
    for key in read(d/"plan.json")["cases"]:
        k = key.split("_",1)[0]
        f = key+".f32"
        frames[k] += 1
        if (d/f).read_bytes() != (files[k]/f).read_bytes():
            raise ValueError(f"Cycles film changed for {key}")
    rows = []
    for k in cases:
        row = dict(case=k, node=before[k]["node"], frames=frames[k], spp=1024)
        for key, scores in variants.items():
            row[key] = group(scores[k])
            for col in ("delta_pct","nrmse_pct","neo","cycles"):
                row[key+"_"+col] = scores[k].get(col,"")
        rows.append(row)
    out.mkdir(parents=True,exist_ok=True)
    write(out/"transfer.csv", rows)
    print("Cycles matched", sum(frames.values()), "frames")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--probe", default="scaled")
    p.add_argument("--match", default="directional")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if not a.check:
        with render_batch() as batch:
            schedule(a.root,a.probe,a.match,batch)
    verify(a.root,a.out,a.probe,a.match,a.check)
