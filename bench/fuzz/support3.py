"""Recheck paired ablations, including the exact duplicates and unresolved inputs."""
import argparse
from collections import Counter
import json
from math import hypot
from pathlib import Path
import statistics

import fog3
from paired import SEEDS, collect, np
from cohort import group
from fuzz_figures import mean
import ports3
from repeat import read
from review2 import write


def status(rows):
    return Counter(group(r) for r in rows.values())


def acceleration(d,out):
    # Eight processes. In each, two sets of eight scenes with distinct triangle
    # counts so the matte -> glass transition always starts a new build.
    cases = read(d/"recipes.json")
    plan = read(d/"plan.json")
    if sorted(cases)!=[a+str(i) for a in "ab" for i in range(8)]:
        raise ValueError("incomplete refit sequence")
    rows = []
    variants = [("baseline","normal",1,1,1),("rebuild","fresh",1,1,1),
                ("static","static",1,1,1),("noskip","noskip",1,1,1),
                ("fused","normal",1,1,0),("legacy","normal",0,1,1),
                ("shipping","normal",0,0,1),("core","normal",1,0,1)]
    for name,mode,core,ref,wf in variants:
        path = d/name
        log = [json.loads(r) for r in (path/"data.jsonl").read_text().splitlines()]
        if [r["name"] for r in log] != sorted(plan["cases"]):
            raise ValueError("incorrect render order")
        for r in log:
            v = plan["cases"][r["name"]]
            if (r["spp"],r["seed"],r["device"],r["denoiser"])!=(v["spp"],v["seed"],"metal","none"):
                raise ValueError(name)
        for key in sorted(cases):
            v = cases[key]
            x = mean(path,key,v)
            if x.shape!=(12,12,3) or len(SEEDS)!=2:
                raise ValueError("unexpected frame")
            rows.append(dict(variant=name,FUZZ_AS=mode,NB_RENDER_CORE=core,NB_PHYSICS_REFERENCE=ref,
                             NB_WAVEFRONT=wf,scene=key,faces=str(v["objects"]["hero"]["faces"]),
                             mean=float(x.mean()),white=int(np.all(x==1.,axis=-1).sum())))
        print(name,[(r["scene"],round(r["mean"],4),r["white"]) for r in rows
                    if r["variant"]==name and r["scene"] in ("a0","a1","b0","b1")])
    write(out/"acceleration.csv",rows)


def optics(root, out):
    rows = []
    for label in ("closeup", "boundary", "interfaces", "facet", "coat-tail"):
        here = root/"early"/label
        cases = read(here/"recipes.json")
        scores = {}
        for name in ("shortgap","directed"):
            r = collect(here,cases,name,cycles_bsdf=name=="directed",save=False,relocated=True)
            if read(here/name/"scores.json") != r:
                raise ValueError(f"score drift in {here}/{name}")
            scores[name] = r
        print(label,*(status(s) for s in scores.values()))
        for k,v in cases.items():
            row = dict(panel=label,case=k,spp=v["spp"])
            for name,s in scores.items():
                row[name]=group(s[k])
                for key in ("neo","cycles","nrmse_pct","delta_pct","neo_half_error_pct","cycles_half_error_pct"):
                    row[name+"_"+key] = s[k].get(key,"")
            rows.append(row)
    write(out/"optics.csv",rows)


def volume(root,src,out):
    fog = root/"fog"
    fog3.test(src, fog, "optics", check=True)
    groups = {}
    for label in ("sun","local","zero"):
        here = fog/label/"shard-000000"
        groups[label] = read(here/"optics/scores.json")
    rows = []
    for k in groups["sun"]:
        row = dict(case=k,dataset=k.split("_")[0])
        for name,scores in groups.items():
            if k not in scores:
                continue
            score = scores[k]
            row[name]=group(score)
            row["node"]=score["node"]
            for key in ("neo","cycles","delta_pct","nrmse_pct","neo_half_error_pct","cycles_half_error_pct"):
                row[name+"_"+key]=score.get(key,"")
        if k in groups["zero"]:
            for key in ("neo","cycles"):
                row["bounce_increment_"+key] = row["local_"+key] - row["zero_"+key]
        rows.append(row)
    write(out/"fog.csv",rows)
    for subset in ("previous", "open"):
        for label in groups:
            print(subset,label,Counter(r[label] for r in rows if r["dataset"]==subset and label in r))
    for key in ("neo","cycles"):
        delta = [r["bounce_increment_"+key] for r in rows if "zero" in r]
        print(key,len(delta),sum(x>0 for x in delta),statistics.median(delta))


def ports(root, out):
    probes = {"shortgap":False, "optics":True}
    rows = ports3.report(root/"ports",probes)
    for r in rows:
        r["half_quadrature"] = hypot(r["neo_half_error_pct"],r["cycles_half_error_pct"])
        r["spatial_to_noise"] = r["nrmse_pct"] / r["half_quadrature"]
    write(out/"ports.csv",rows)


def angular(d, out, names):
    angles = []
    cases = read(d/"recipes.json")
    for model in ["cycles",*names]:
        enter, leave = [], []
        for side, values in zip(["enter","exit"],[enter,leave]):
            for i in range(32):
                k=f"{side}_{i}"
                a=mean(d if model=="cycles" else d/model,k,cases[k])
                mid=len(a)//2
                values.append(float(a.mean()))
                angles.append(dict(model=model,side=side,bin=i,mean=float(a.mean()),
                    white=int(np.all(a==1.,axis=-1).sum()),opposite_corner_difference=float(
                    abs(a[:mid//2,:mid//2].mean()-a[-mid//2:,-mid//2:].mean()))))
        print(model,statistics.mean(enter),statistics.mean(leave),statistics.mean(enter)/statistics.mean(leave),
              sum(r["white"]>0 for r in angles if r["model"]==model and r["side"]=="exit"))
    write(out/"angles.csv",angles)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("src",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--only",nargs="+",default=["fog","optics","ports","angular","acceleration"])
    p.add_argument("--after",default="guarded")
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    if "acceleration" in a.only:
        acceleration(a.root/"asprobe",a.out)
    if "optics" in a.only:
        optics(a.root,a.out)
    if "fog" in a.only:
        volume(a.root,a.src,a.out)
    if "ports" in a.only:
        ports(a.root,a.out)
    if "angular" in a.only:
        angular(a.root/"confirm/flux",a.out,["shortgap",a.after,"match"])
