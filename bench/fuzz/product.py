"""Simple random draw, measuring each renderer's default transport and its unclamped control."""
import argparse
from collections import Counter
from pathlib import Path
import random

from cohort import group
from paired import AUDIT, collect, digest, prepare, r6_probe, render_batch, run
from repeat import read
from resample import screen


def selection(rows, n=1000, seed=73911):
    # Exclude neither difficult materials nor failed/black pairs. Draw by index
    # only, independently of the score and of the order of the shard directories.
    keys = sorted(rows, key=lambda k: rows[k][0]["index"])
    return {k: rows[k][0] for k in random.Random(seed).sample(keys, n)}


def measure(root, recipes, probe, check=False):
    product, control = ("product6", "control6") if r6_probe(probe) else ("product", "control")
    with render_batch() as batch:
        for profile in (product, control):
            dest = root/profile
            if not dest.exists() and not check:
                prepare(dest, recipes, profile=profile)
                run(dest, [probe], profile=profile, batch=batch, workers=3)
            if (read(dest/"recipes.json") != recipes or
                    read(dest/probe/"source.json")["binary"] != digest(AUDIT/probe)):
                raise ValueError("changed pair")
    off = {}
    for profile in (control, product):
        dest = root/profile
        options = dict(capture=off) if profile == control else dict(control=off)
        scores = collect(dest, recipes, probe, save=not check, profile=profile, **options)
        if check and scores != read(dest/probe/"scores.json"):
            raise ValueError("failed product replay")
    print(root, Counter(map(group, scores.values())), flush=True)
    return scores


def campaign(src, out, probe, check=False, count=1000, batch=500, high=True):
    cases = selection(screen(src, "shortgap"), count)
    low, final = {}, {}
    print("profile", "R6" if r6_probe(probe) else "R5", flush=True)
    for stage in (["screen", "retry"] if high else ["screen"]):
        if stage == "retry":
            cases = {k: dict(v, spp=1024) for k,v in cases.items() if group(low[k]) != "pass"}
        for start in range(0,len(cases),batch):
            recipes = {k: cases[k] for k in list(cases)[start:start+batch]}
            scores = measure(out/stage/f"shard-{start:06}", recipes, probe, check)
            if stage == "screen":
                low.update(scores)
            final.update(scores)
    print("draw", Counter(map(group, low.values())), "final", Counter(map(group, final.values())))
    return low, final


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("probe")
    p.add_argument("--check", action="store_true")
    p.add_argument("--batch", type=int, default=500)
    p.add_argument("--screen-only", action="store_true")
    a = p.parse_args()
    campaign(a.src, a.out, a.probe, check=a.check, high=not a.screen_only, batch=a.batch)
