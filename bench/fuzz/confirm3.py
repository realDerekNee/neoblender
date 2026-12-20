"""Small independent, paired checks for each R3 change, with optional R2 replays."""
import argparse
from pathlib import Path
from collections import Counter

from cohort import group
import diagonal
from paired import collect, HERE, prepare, render_batch, run
from repeat import import_pair, read
from review2 import write

R3 = HERE/"r3"
RECIPES = R3/"regressions"


def cases():
    scenes = read(RECIPES/"directional.json")
    scenes.update(read(RECIPES/"smooth.json"))
    mini = read(HERE/"r2/minimal.json")["r2048"]["recipe"]
    scenes["min_r2048"] = dict(mini, spp=4096)
    return scenes


def render(root, before, after, match, replay=None):
    # Separate names for the exact same executable under two different BSDF flags.
    with render_batch() as jobs:
        diagonal.schedule(root/"diagonal",before,after,jobs)
        d = root/"material"
        prepare(d, cases())
        run(d,[before,after],batch=jobs, workers=2)
        run(d,[match],batch=jobs, cycles=False, cycles_bsdf=True)
        for profile in ("product", "control"):
            dest = root/profile
            prepare(dest,read(RECIPES/"smooth.json"),profile=profile)
            run(dest,[before,after],batch=jobs,profile=profile)
        if replay:
            for panel in ("facet", "flux"):
                dest = root/panel
                import_pair(replay/panel, dest, before)
                run(dest,[after],cycles=False,batch=jobs)
                run(dest,[match],cycles=False,batch=jobs,cycles_bsdf=True)


def verify(root, before, after, match, out, replay=False):
    geom = diagonal.check(root/"diagonal",before,after,replay)
    if out:
        out.mkdir(parents=True,exist_ok=True)
        write(out/"diagonal.csv",geom)
    rows = []
    for panel in ("material","product","facet","flux"):
        d = root/panel
        if panel in ("facet","flux") and not d.exists():
            continue
        recipe = read(d/"recipes.json")
        if panel=="material" and recipe != cases():
            raise ValueError("material fixture changed")
        if panel=="product" and recipe != read(RECIPES/"smooth.json"):
            raise ValueError("product fixture changed")
        names = [before,after] if panel=="product" else [before,after,match]
        if match in names and read(d/after/"source.json")["binary"] != read(d/match/"source.json")["binary"]:
            raise ValueError("different probes on two sides of the BSDF ablation")
        for probe in names:
            kwargs = dict(save=not replay, relocated=replay)
            if panel=="product":
                off = {}
                ctrl = root/"control"
                if (read(ctrl/"recipes.json") != recipe or
                    read(ctrl/probe/"source.json")["binary"] != read(d/probe/"source.json")["binary"]):
                    raise ValueError("control input changed")
                control_scores = collect(ctrl,recipe,probe,profile="control",capture=off,**kwargs)
                if replay and read(ctrl/probe/"scores.json") != control_scores:
                    raise ValueError("clipping control drift")
                kwargs.update(profile="product", control=off)
            scores = collect(d, recipe, probe, cycles_bsdf=probe==match,**kwargs)
            if replay and read(d/probe/"scores.json") != scores:
                raise ValueError("score drift")
            print(panel,probe,Counter(map(group,scores.values())))
            for k,r in scores.items():
                row = dict(panel=panel,probe=probe,case=k,result=group(r))
                row.update({field:r.get(field,"") for field in (
                    "neo","cycles","delta_pct","nrmse_pct","neo_half_error_pct","cycles_half_error_pct",
                    "neo_clip_pct","cycles_clip_pct","clip_gap_pp","spp_per_seed")})
                rows.append(row)
                if panel in ("product","material"):
                    print(probe,k,group(r),round(r["delta_pct"],5),round(r["nrmse_pct"],5))
    if out:
        write(out/"confirmation.csv",rows)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("before")
    p.add_argument("after")
    p.add_argument("match")
    p.add_argument("--r2",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    if not a.check:
        render(a.root,a.before,a.after,a.match,a.r2)
    verify(a.root,a.before,a.after,a.match,a.out,a.check)
