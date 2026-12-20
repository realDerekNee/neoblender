"""Check precision at fixed product defaults, reusing the frozen blind sample."""
from collections import Counter
import argparse
from pathlib import Path

from paired import collect, prepare, render_batch, run, HERE
from cohort import group
from repeat import read
from review2 import write


def inputs(root,draw):
    yield "target",root/"scale"
    for shard in sorted((root/"product"/draw).glob("shard-*")):
        yield shard.name,shard


def render(root, old, new, draw, target=True):
    with render_batch() as batch:
        for label,d in inputs(root,draw):
            if label=="target" and not target:
                continue
            for profile in ("product","control"):
                here=d/profile
                if label=="target":
                    prepare(here,read(HERE/"r3/regressions/product-scale.json"),profile=profile)
                    run(here,[old,new],profile=profile,batch=batch)
                elif not (here/new).exists():
                    run(here,[new],cycles=False,profile=profile,batch=batch)


def score(root,old,new,draw,out,check):
    rows = []
    versions={}
    keys=set()
    for label,d in inputs(root,draw):
        data = read(d/"product/recipes.json")
        if data!=read(d/"control/recipes.json"):
            raise ValueError("control input")
        if label=="target":
            if data!=read(HERE/"r3/regressions/product-scale.json"):
                raise ValueError("target changed")
        else:
            if keys.intersection(data):
                raise ValueError("duplicate draw")
            keys.update(data)
        scores = {}
        for name in (old,new):
            capture = {}
            for profile in ("control","product"):
                here=d/profile
                meta=read(here/name/"source.json")
                if meta["device"]!="metal" or versions.setdefault(name,meta["binary"])!=meta["binary"]:
                    raise ValueError("changed probe")
                options=dict(capture=capture) if profile=="control" else dict(control=capture)
                save=not check and (label=="target" or name==new)
                r=collect(here,data,name,save=save,profile=profile,relocated=True,**options)
                if not save and read(here/name/"scores.json")!=r:
                    raise ValueError(f"score drift {here}/{name}")
            scores[name]=r
        for k,v in data.items():
            row=dict(case=k,shard=label,units=v["units"],spp=v["spp"])
            for name,r in scores.items():
                row[name]=group(r[k])
                for key in ("neo","cycles","delta_pct","nrmse_pct","clip_gap_pp"):
                    row[name+"_"+key]=r[k].get(key,"")
            rows.append(row)
            if label=="target":
                print(k,[(name,round(row[name+"_delta_pct"],4),round(row[name+"_nrmse_pct"],4)) for name in scores])
    if draw=="screen" and len(keys)!=1000:
        raise ValueError("missing draws")
    for k in ("all","meters","feet","inches","centimeters","millimeters"):
        active=[r for r in rows if r["shard"]!="target" and k in ("all",r["units"])]
        print(k,len(active),*(Counter(r[n] for r in active) for n in [old,new]))
    write(out/f"scale-{draw}.csv",rows)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("old")
    p.add_argument("new")
    p.add_argument("--draw",choices=["screen","retry"],default="screen")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    if not a.check:
        render(a.root,a.old,a.new,a.draw,not (a.root/"scale").exists())
    score(a.root,a.old,a.new,a.draw,a.out,a.check)
