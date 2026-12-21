"""Replay every changed final-batch pair at its scored budget, with one shared Cycles draw.
Optional independent seeds repeat the two endpoints at 1024 spp. They never enter acceptance.
"""
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

from lineage import D,F,H,HERE,PREV
sys.path.insert(0,str(HERE.parent/"r11"))
from drive import Run,lease,footprint
from compare import read,save,js

SCORED=(233,9941)
FRESH=tuple(510007+2039*i for i in range(16))
TOL=1.e-6
FIELDS=("delta_pct","nrmse_pct","clip_gap_pp")
SCREEN=("screen_energy_pct","screen_nrmse_pct","screen_gap_pp")


def endpoint(key):
    x,y=(read(d/(key+".csv")) for d in (PREV,D/"main"))
    assert [r["case"] for r in x]==[r["case"] for r in y] and len(x)==1000
    return {r["case"]:(r,s) for r,s in zip(x,y)}


def targets(key,mode):
    rows=endpoint(key)
    plan={}
    for name,(a,b) in rows.items():
        assert a["spp"]==b["spp"] and a["cycles_digest"]==b["cycles_digest"]
        if a["status"]=="black-both":
            assert a["status"]==b["status"]
            continue
        differences=[abs(float(a[k])-float(b[k])) for k in FIELDS]
        if mode=="seeds":
            if max(differences)>TOL or a["status"]!=b["status"]:plan[name]=1024
        elif mode=="screen":
            if int(a["spp"])==1024 and (a["screen"]!=b["screen"] or
                 any(abs(float(a[k])-float(b[k]))>TOL for k in SCREEN)):plan[name]=64
        elif mode=="final":
            if a["neo_digest"]!=b["neo_digest"] or max(differences)>0 or a["status"]!=b["status"]:
                plan[name]=int(a["spp"])
        else: raise ValueError(mode)
    return plan


def get_reference(runner,cases,role,seeds,path):
    assert runner.execute(path,cases,role)=="5.3.0"
    plan=js(path/"plan.json")
    settings=runner.paired.settings(role,0)
    assert plan["profile"]==role and plan["cycles"]==settings
    actual=js(path/"actual.json")
    assert actual.keys()==plan["cases"].keys()
    dest=path/runner.NAME
    assert not any(t in (dest/"run.log").read_text() for t in ("Metal retry","unavailable","could not be read"))
    records=[json.loads(l) for l in (dest/"data.jsonl").read_text().splitlines()]
    assert len(records)==len(actual)==len(set(x["name"] for x in records))
    for r in records:
        name=r["name"]
        c=plan["cases"][name]
        cpu=actual[name]
        assert cpu["device"]=="CPU" and cpu["settings"]==dict(settings,samples=c["spp"],seed=c["seed"])
        assert (r["device"],r["denoiser"],r["seed"],r["spp"])==("metal","none",c["seed"],c["spp"])
    out={}
    for k,v in cases.items():
        images=np.empty((2,len(seeds),16,16,3))
        for i,folder in enumerate((path,dest)):
            for j,seed in enumerate(seeds):
                layers=[runner.paired.accept.rgb(folder,f'{k}_{t["seed"]-seed}_{seed}',t)
                         for t in runner.paired.frames(v,seed,path)]
                images[i,j]=np.mean(layers,axis=0)
        assert np.isfinite(images).all()
        out[k]=images
    return out


def pair(a,b):
    return hashlib.sha256(a.astype("<f8").tobytes()+b.astype("<f8").tobytes()).hexdigest()


def replay(key,mode,part,parts):
    from recheck import summary,runner
    import isolate
    assert runner.BIN==runs[-1].binary
    seeds=FRESH if mode=="seeds" else SCORED
    isolate.SEEDS=isolate.paired.SEEDS=runner.paired.SEEDS=seeds
    assert not set(FRESH)&set(SCORED)
    all_cases=runner.draw()
    plan=targets(key,mode)
    cohort=list(plan)[part::parts]
    assert cohort
    initial=endpoint(key)
    cases={k:dict(all_cases[k],spp=plan[k]) for k in cohort}
    roles=runner.PROFILES[key]
    print(key,mode,part,parts,len(cases),"targets",len(seeds),"seeds",flush=True)
    with tempfile.TemporaryDirectory(dir=runs[-1].work) as td:
        first,second=[get_reference(runner,cases,role,seeds,Path(td)/role) for role in roles]
    order=(0,7) if mode=="seeds" else (0,1,2,3,4,5,6,7,0,7)
    rows=[]
    audit=[]
    baseline={}
    for ticket,stage in enumerate(order):
        lease()
        r=runs[stage]
        b=r.valid()
        if ticket==order.index(7):
            on={k:first[k][1] for k in cases}
            off={k:second[k][1] for k in cases}
        else:
            on,off=[isolate.metal(r.binary,{},cases,role) for role in roles]
        for k in cases:
            x,t,y,u=on[k],off[k],first[k][0],second[k][0]
            if not ticket: baseline[k]=(x,t)
            assert np.isfinite([x,t,y,u]).all() and min(m.mean() for m in [x,t,y,u])>0
            stats=summary(x,y,t,u)
            assert "delta_pct" in stats
            ref=pair(y,u)
            if mode=="final": assert ref==initial[k][0]["cycles_digest"],(key,k,ref,initial[k][0]["cycles_digest"])
            shift=100*(x-baseline[k][0]).mean((1,2,3))/y.mean()
            row=dict(case=k,spp=plan[k],step=stage,repeat=int(ticket>=8),commit=r.rev,
                     binary=b["binaries"][r.name],seeds=len(seeds),**stats,
                     shift_pp=shift.mean(),shift_se=shift.std(ddof=1)/len(seeds)**.5,
                     product_mean=x.mean(),control_mean=t.mean(),reference_mean=y.mean(),
                     reference_control_mean=u.mean(),cycles_pair=ref,neo_pair=pair(x,t),
                     peak_change=float(np.max(abs(x-baseline[k][0]))),
                     peak_control_change=float(np.max(abs(t-baseline[k][1]))))
            if key=="r6":
                # Preserve the original scoring fields. These two diagnostics do not add gates.
                row["neo_isolated"]=runner.paired.accept.isolated(x.mean(0))
                row["cycles_isolated"]=runner.paired.accept.isolated(y.mean(0))
                if mode!="seeds":
                    for label,img in (("neo",x),("cycles",y)):
                        row[label+"_half_error_pct"]=50*np.sqrt(np.mean((img[0]-img[1])**2)/
                                                              np.mean(y.mean(0)**2))
            rows.append(row)
            if mode=="seeds":
                for j,seed in enumerate(seeds):
                    audit.append(dict(case=k,step=stage,seed=seed,neo=x[j].mean(),cycles=y[j].mean(),
                                      control=t[j].mean(),cycles_control=u[j].mean(),peak=x[j].max()))
        print("measured step",stage,"repeat",int(ticket>=8),flush=True)
    label=key+"-"+mode+"-"+str(part)
    output=D/"trace"
    output.mkdir(exist_ok=True)
    save(output/(label+".csv"),rows)
    if audit: save(output/(label+"-draws.csv"),audit)
    print("wrote",label,len(rows),flush=True)


if __name__=="__main__":
    if not __debug__: raise RuntimeError("assertions required")
    key,mode,*args=sys.argv[1:]
    if mode=="plan":
        for k in ("final","screen","seeds"):
            a=targets(key,k)
            print(key,k,len(a),list(a.values()).count(1024))
    else:
        lease()
        footprint()
        runs=[Run(r["commit"]) for r in js(D/"source.json")["steps"]]
        assert (runs[0].rev,runs[-1].rev)==(F,H)
        part,parts=map(int,args or [0,1])
        assert 0<=part<parts
        replay(key,mode,part,parts)
        footprint()
        lease()
