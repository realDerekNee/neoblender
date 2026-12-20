"""Ablate bounce budget and finite source separately on the entire all-black stratum."""
import argparse
from collections import Counter
from pathlib import Path

from cohort import group
from resample import retry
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
    for label,cases in groups.items():
        print(label, Counter(k.split("_")[0] for k in cases), flush=True)
        retry(out/label, cases, probe, 300, check=check, volume_bounces=1)
    # Matched light-on, no-bounce control verifies nonzero continuation
    # independently of the amount of illumination supplied by the area light.
    keys = list(groups["local"])[::13]
    controls = {k:dict(groups["local"][k],volume_bounces=0) for k in keys}
    retry(out/"zero",controls,probe,300,check=check)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("probe")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    test(a.src, a.out, a.probe, a.check)
