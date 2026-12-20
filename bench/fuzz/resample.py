"""Rejudge every failed screen at fixed higher spp, preserving the original population."""
import argparse
from collections import Counter
from pathlib import Path
import shutil

from cohort import group
from paired import AUDIT, collect, digest, flags, prepare, run
from repeat import read


def screen(source, probe, *, cycles_bsdf=False):
    rows = {}
    for path in sorted(source.glob("shard-*")):
        recipes, scores = read(path/"recipes.json"), read(path/probe/"scores.json")
        if recipes.keys() != scores.keys() or recipes.keys() & rows.keys():
            raise ValueError("duplicate or missing draws")
        meta = read(path/probe/"source.json")
        if meta["env"] != flags("metal","physics",0,cycles_bsdf) or meta["device"]!="metal":
            raise ValueError("screen profile mismatch")
        if meta["binary"] != digest(AUDIT/probe):
            raise ValueError("kernel changed since screen")
        for k, v in recipes.items():
            if k != f'r{v["index"]}' or (v["w"], v["h"], v["spp"]) != (16,16,64):
                raise ValueError("unexpected screen")
            rows[k] = v, scores[k]
    if not rows:
        raise ValueError("empty screen")
    return rows


def high_cases(rows):
    # Zero-denominator pairs need a new volume setting in BOTH passes.
    return {k: dict(v, spp=1024) for k,(v,r) in rows.items() if group(r) not in ("pass", "black-both")}


def split_cases(rows):
    """Replay even unclassifiable dark pairs, changing depth only on sun-only fog."""
    from scenes import volume_case
    high, dark = high_cases(rows), {}
    for k, (v, r) in rows.items():
        if group(r) == "black-both":
            if v["world"].get("fog_density", 0) and all(l["kind"]["type"] == "sun" for l in v["lights"]):
                dark[k] = dict(volume_case(v), spp=1024)
            else:
                high[k] = dict(v, spp=1024)
    return high, dark


def retry(out, cases, probe, batch, *, check=False, workers=3, **kwargs):
    results = {}
    names = list(cases)
    for start in range(0, len(names), batch):
        dest = out/f"shard-{start:06}"
        recipes = {k:cases[k] for k in names[start:start+batch]}
        if not dest.exists():
            if check:
                raise ValueError(f"missing {dest}")
            if shutil.disk_usage(AUDIT).free < 400_000_000:
                raise RuntimeError("low disk")
            prepare(dest, recipes, **kwargs)
            run(dest, [probe], workers=workers, **kwargs)
        meta = read(dest/probe/"source.json")
        expected = flags("metal","physics",kwargs.get("volume_bounces",0),kwargs.get("cycles_bsdf",False))
        if (read(dest/"recipes.json") != recipes or meta["binary"] != digest(AUDIT/probe)
                or meta["device"] != "metal" or meta["env"] != expected):
            raise ValueError(f"changed inputs or probe in {dest}")
        actual = collect(dest, recipes, probe, save=not check, **kwargs)
        if check and actual != read(dest/probe/"scores.json"):
            raise ValueError(f"failed replay {dest}")
        results.update(actual)
        print(dest, len(results), "/", len(cases), Counter(map(group, actual.values())), flush=True)
    return results


def follow_up(src, out, probe, batch, check=False, workers=3, *, cycles_bsdf=False, volume_probe=None):
    """Only the original failures get a second opportunity, at exactly 1024 spp."""
    from review3 import export
    rows = screen(src, probe, cycles_bsdf=cycles_bsdf)
    results = []
    for label, recipes, bounces in zip(("retry", "fog/sun"), split_cases(rows), (0, 1), strict=True):
        use = volume_probe if volume_probe and bounces else probe
        final = retry(out/label, recipes, use, batch, check=check, workers=workers,
                      volume_bounces=bounces, cycles_bsdf=cycles_bsdf)
        results.append({k:(v, final[k]) for k,v in recipes.items()})
    if not check:
        export(out, "physics", rows, *results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--probe", default="shortgap")
    p.add_argument("--batch", type=int, default=520)
    p.add_argument("--volume-probe", help="Volume-aware probe when replaying a legacy screen")
    p.add_argument("--cycles-bsdf", action="store_true")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    follow_up(a.src, a.out, a.probe, a.batch, check=a.check, cycles_bsdf=a.cycles_bsdf, volume_probe=a.volume_probe)
