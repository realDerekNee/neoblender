"""Ablate bounce budget and finite source separately on the entire all-black stratum."""
import argparse
from collections import Counter
from pathlib import Path

from cohort import group
from paired import collect, render_batch, run, prepare
from repeat import read
from scenes import volume_case


def selected(root):
    for dataset in ("previous", "open"):
        for shard in sorted((root/dataset).glob("shard-*")):
            recipes = read(shard/"recipes.json")
            scores = read(shard/"shortgap/scores.json")
            if recipes.keys() != scores.keys():
                raise ValueError("incomplete screen")
            for k, r in scores.items():
                if group(r) == "black-both":
                    yield dataset+"_"+k, recipes[k]


def panels(root):
    cases = dict(selected(root))
    return {label: {k:dict(volume_case(v, finite=finite), spp=1024) for k,v in cases.items()}
            for label,finite in (("sun",False),("local",True))}


def test(root, out, probe, check=False):
    groups = panels(root)
    # Matched light-on, no-bounce control verifies nonzero continuation
    # independently of the amount of illumination supplied by the area light.
    keys = list(groups["local"])[::13]
    controls = {k:dict(groups["local"][k],volume_bounces=0) for k in keys}
    groups["zero"] = controls
    with render_batch() as jobs:
        for label,cases in groups.items():
            print(label, Counter(k.split("_")[0] for k in cases), flush=True)
            dest = out/label/"shard-000000"
            bounces = int(label != "zero")
            if not check and not dest.exists():
                prepare(dest, cases, volume_bounces=bounces)
                run(dest, [probe], volume_bounces=bounces, batch=jobs, workers=3)
            if read(dest/"recipes.json") != cases:
                raise ValueError("volume inputs changed")
    for label,cases in groups.items():
        dest = out/label/"shard-000000"
        scores = collect(dest,cases,probe,volume_bounces=int(label!="zero"),save=not check,relocated=check)
        if check and read(dest/probe/"scores.json") != scores:
            raise ValueError(f"score drift {label}")
        print(label,Counter(map(group,scores.values())))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("probe")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    test(a.src, a.out, a.probe, a.check)
