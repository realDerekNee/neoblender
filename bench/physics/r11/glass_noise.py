"""Separate the two large glass score changes from the fixed two-seed decisions."""
import hashlib
from pathlib import Path

import numpy as np

from drive import OUTPUT, Run, footprint, lease, sha
from compare import read, save

FOLDER=OUTPUT/"5603fd1edb9e"
CASES=("r884","r1093","r4722")


def paired_change(x,y,ref):
    values=100*(x-y).mean((1,2,3))/ref.mean()
    return float(values.mean()),float(values.std(ddof=1)/np.sqrt(len(values)))


def analyze():
    lease()
    footprint()
    manifest=read(FOLDER/"steps.csv")
    runs=[Run(s["probe_source"]) for s in manifest]
    for r,s in zip(runs,manifest,strict=True):
        assert r.binary.with_suffix(".sha").read_text().strip()==r.rev
        assert sha(r.binary)==s["probe_sha256"]
    for r in [runs[0],runs[-1]]: r.valid()
    import recheck
    import isolate
    from random10 import runner
    assert Path(recheck.__file__).parent.name=="r10" and runner.BIN==runs[-1].binary
    cases=runner.draw()
    plan={k:dict(cases[k],spp=1024) for k in CASES}
    original=(233,9941)
    fresh=tuple(190001+1021*i for i in range(32))
    assert not set(original)&set(fresh)
    rows=[]
    per_seed=[]
    for label,seeds in (("scored",original),("diagnostic",fresh)):
        lease()
        isolate.SEEDS=isolate.paired.SEEDS=seeds
        films=recheck.replay(plan,"product6",seeds)
        before={}
        for i,v in enumerate(runs):
            lease()
            paths=isolate.metal(v.binary,{},plan,"product6") if i+1<len(runs) else None
            for k in CASES:
                x=films[k][2] if paths is None else paths[k]
                y=films[k][0]
                assert np.isfinite([x,y]).all() and min(x.mean(),y.mean())>0
                if not i: before[k]=x
                delta,se=paired_change(x,y,y)
                spatial=100*np.linalg.norm((x-y).mean(0))/np.linalg.norm(y.mean(0))
                movement,movement_se=paired_change(x,before[k],y)
                expected=100*np.sqrt((x-y).var(0,ddof=1).mean()/len(seeds)/np.square(y.mean(0)).mean())
                if label=="scored" and i in (0,len(runs)-1):
                    source=next(r for r in read(v.outputs/"r6.csv") if r["case"]==k)
                    assert abs(delta-float(source["delta_pct"]))<0.0001,(v.key,k,delta)
                    assert abs(spatial-float(source["nrmse_pct"]))<0.0001,(v.key,k,spatial)
                rows.append(dict(case=k,group=label,step=i,source=v.rev,seeds=len(seeds),energy_pct=delta,
                                 energy_se_pp=se,nrmse_pct=spatial,spatial_noise_pct=expected,
                                 shift_vs_base_pp=movement,shift_se_pp=movement_se,metal_mean=x.mean(),
                                 cycles_mean=y.mean(),max_abs_delta_vs_base=np.abs(x-before[k]).max(),
                                 metal=hashlib.sha256(x.tobytes()).hexdigest(),
                                 cycles=hashlib.sha256(y.tobytes()).hexdigest()))
                for seed,img,ref in zip(seeds,x,y,strict=True):
                    per_seed.append(dict(case=k,group=label,step=i,seed=seed,mean=img.mean(),peak=img.mean(2).max(),
                                         cycles=ref.mean(),cycles_peak=ref.mean(2).max()))
                print(v.key,k,label,delta,spatial,movement,movement_se,flush=True)
    save(FOLDER/"glass.csv",rows)
    save(FOLDER/"glass-seeds.csv",per_seed)
    lease()
    footprint()


if __name__=="__main__":
    if not __debug__: raise RuntimeError("assertions required")
    analyze()
