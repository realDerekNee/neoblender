"""Separate the historical r3921 clamp mismatch from R10 regressions."""
from copy import deepcopy
import sys
import numpy as np
from recheck import replay, summary, runner, SEEDS, OUT, save


def variants():
    v=dict(runner.draw()["r3921"],spp=1024)
    assert v["objects"]["hero"]["material"]["roughness"]==.94
    assert len(v["lights"])==1 and v["lights"][0]["kind"]["size"]==[5.,5.]
    yield "original",v
    yield "environment_only",dict(v,lights=[])
    yield "area_only",dict(v,world=dict(preset="solid",strength=0,bg_color=[0.]*3))
    for size in (10.,20.,40.):
        w=deepcopy(v)
        w["lights"][0]["kind"]["size"]=[size]*2
        yield f"area_{int(size)}cm",w
    for power in (.5,.25):
        w=deepcopy(v)
        w["lights"][0]["energy"]*=power
        yield f"power_{int(power*100)}pct",w
    for rough in (.5,.78):
        w=deepcopy(v)
        w["objects"]["hero"]["material"]["roughness"]=rough
        yield f"rough_{int(rough*100)}",w
    w=deepcopy(v)
    del w["objects"]["side"]
    yield "no_side",w


def run():
    draws=dict(variants())
    seeds=SEEDS[:8]
    on,off=[replay(draws,role,seeds) for role in ("product","control")]
    rows=[]
    for name in draws:
        for i,engine in enumerate(["r9","integrated"],1):
            a,b=on[name],off[name]
            def lost(j):
                return 100*(1-a[j].mean()/b[j].mean())
            def seed_lost(j):
                return 100*(1-a[j].mean((1,2,3))/b[j].mean((1,2,3)))
            sample=seed_lost(i)-seed_lost(0)
            stats=summary(a[i],a[0],b[i],b[0])
            rows.append(dict(case=name,engine=engine,seeds=len(seeds),spp=1024,cycles_reduction_pct=lost(0),
                             neo_reduction_pct=lost(i),gap_se_pp=sample.std(ddof=1)/np.sqrt(len(sample)),**stats))
        print(name,lost(0),lost(2),flush=True)
    save(OUT/"r3921-variants.csv",rows)


if __name__=="__main__":
    if "check" in sys.argv: print(list(dict(variants())))
    else: run()
