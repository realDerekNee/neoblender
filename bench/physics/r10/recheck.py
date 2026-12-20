"""Independent seeds for the old eight and any lost cases. Never overwrite the scored draws."""
import hashlib
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import tempfile
import numpy as np
from project import ARCH, OUT, WORK, sha
from compare import OLD, read, save, js
from random10 import runner
paired=runner.paired
LEGACY=ARCH/"corrected/probe/audit9"
SEEDS=tuple(190001+1021*i for i in range(16))


def selected(key,available=True):
    old={r["case"]:r for r in read(OLD/(key+".csv"))}
    keep={k:"prior-eight" for k,r in old.items() if r["status"] not in ("black-both","pass") and key=="r5"}
    assert len(keep)==(8 if key=="r5" else 0)
    if available and (OUT/(key+".csv")).exists():
        rows=read(OUT/(key+".csv"))
        lost=[r for r in rows if old[r["case"]]["status"]=="pass" and r["status"]!="pass"]
        # Bound the use of a shared lease if an entire feature fails. Pick the
        # strongest examples first. Never change the formal cohort's denominator.
        lost.sort(key=lambda r:(r["status"]=="strong",abs(float(r["delta_pct"] or 0)),float(r["nrmse_pct"] or 0)),reverse=True)
        for r in lost[:24]:
            keep[r["case"]]="lost"
        print(key,len(lost),"lost; replay",keep,flush=True)
    return keep


def replay(cases,role,seeds):
    runner.check_lease()
    paired.SEEDS=seeds
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        root=Path(tmp)/role
        runner.execute(root,cases,role)
        legacy=root/"r9"
        legacy.mkdir()
        env={k:v for k,v in os.environ.items() if not k.startswith(("NB_","HB_"))}
        env.update(paired.flags("metal",role,0,False))
        with (legacy/"data.jsonl").open("w") as data,(legacy/"run.log").open("w") as log:
            sp.run(["nice","-n","12",LEGACY,root/"plan.json",legacy,"metal"],env=env,stdout=data,stderr=log,check=True)
        job=js(root/"plan.json")
        assert job["cycles"]==paired.settings(role,0)
        actual=js(root/"actual.json")
        assert actual.keys()==job["cases"].keys()
        for k,v in job["cases"].items():
            assert actual[k]["device"]=="CPU" and actual[k]["settings"]==dict(job["cycles"],samples=v["spp"],seed=v["seed"])
        for folder in (root/runner.NAME,legacy):
            log=(folder/"run.log").read_text()
            assert not any(e in log for e in ("Metal retry","unavailable","could not be read"))
            data=[json.loads(t) for t in (folder/"data.jsonl").read_text().splitlines()]
            assert len(data)==len(job["cases"])==len(set(r["name"] for r in data))
            for r in data:
                c=job["cases"][r["name"]]
                assert (r["spp"],r["seed"],r["device"],r["denoiser"])==(c["spp"],c["seed"],"metal","none")
        out={}
        for name,v in cases.items():
            film=np.empty((3,len(seeds),16,16,3))
            for j,seed in enumerate(seeds):
                parts=[(f'{name}_{w["seed"]-seed}_{seed}',w) for w in paired.frames(v,seed,root)]
                for i,folder in enumerate((root,legacy,root/runner.NAME)):
                    film[i,j]=np.mean([paired.accept.rgb(folder,k,w) for k,w in parts],axis=0)
            out[name]=film
        return out


def summary(x,y,offx,offy):
    a,b=x.mean(0),y.mean(0)
    if min(a.mean(),b.mean(),offx.mean(),offy.mean())<=0: return dict(passed=False,reason="black")
    delta=100*(a.mean()/b.mean()-1)
    spatial=100*np.linalg.norm(a-b)/np.linalg.norm(b)
    gap=100*abs(a.mean()/offx.mean()-b.mean()/offy.mean())
    energy=100*(x-y).mean((1,2,3))/y.mean()
    se=energy.std(ddof=1)/len(x)**.5
    noise=100*np.sqrt(np.mean((x-y).var(axis=0,ddof=1))/len(x)/np.mean(b*b))
    return dict(delta_pct=delta,nrmse_pct=spatial,clip_gap_pp=gap,energy_se_pp=se,spatial_noise_pct=noise,
                passed=abs(delta)<=2 and spatial<=6 and gap<=1)


def run(key,plan):
    if not plan:return
    cases=runner.draw()
    cases={k:dict(cases[k],spp=1024) for k in plan}
    assert sha(LEGACY)==js(OLD/(key+".json"))["signature"]["audit9"]
    assert sha(runner.BIN)==js(OUT/"source.json")["hash"][runner.BIN.name]
    on,off=[replay(cases,role,SEEDS) for role in runner.PROFILES[key]]
    rows=[]
    per_seed=[]
    for k,reason in plan.items():
        for i,name in enumerate(["cycles","r9","integrated"]):
            for j,seed in enumerate(SEEDS):
                per_seed.append(dict(case=k,group=reason,engine=name,seed=seed,mean=on[k][i,j].mean(),
                                     control_mean=off[k][i,j].mean(),peak=on[k][i,j].mean(2).max(),
                                     digest=hashlib.sha256(on[k][i,j].tobytes()+off[k][i,j].tobytes()).hexdigest()))
            if i:
                stats=summary(on[k][i],on[k][0],off[k][i],off[k][0])
                rows.append(dict(case=k,group=reason,engine=name,spp=1024,seeds=len(SEEDS),**stats))
                print(key,k,name,stats,flush=True)
    save(OUT/(key+"-extra.csv"),rows)
    save(OUT/(key+"-extra-seeds.csv"),per_seed)


if __name__=="__main__":
    if sys.argv[1:]==["check"]:
        print(selected("r5",False),selected("r6",False))
        assert len(set(SEEDS))==16 and not set(SEEDS)&{233,9941}
        assert sha(LEGACY)==js(OLD/"r5.json")["signature"]["audit9"]
        x=np.ones((16,16,16,3))
        assert summary(x,x,x,x)["passed"] and not summary(x,x,x,x*1.03)["passed"]
    else:
        for key in ("r5","r6"):run(key,selected(key))
