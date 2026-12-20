"""Paired R6 replay of the two status changes and the additional historical core case."""
from hashlib import sha256
import sys
import numpy as np
from project import AUDIT, OUT, ROOT, sha
from compare import index, save, js
import recheck
from recheck import runner, paired, LEGACY, SEEDS
import isolate

PATCH="9256147e26e8bb8ac96339cf61a170d17d83a148"
CANDIDATE=AUDIT/("p"+PATCH[:10])
NAMES=("r4324","r3578","r10265")
CORE=dict(NB_RENDER_CORE="1",NB_WAVEFRONT="1")


def inputs():
    cases=runner.draw()
    assert sha(CANDIDATE)==js(OUT/"separated/source.json")["hash"][CANDIDATE.name]
    assert sha(LEGACY)==js(recheck.OLD/"r6.json")["signature"]["audit9"]
    plan=js(ROOT/"target/r7/rough/plan.json")
    assert plan["cycles"]==paired.settings("product6",0)
    for k in ["r4324","r10265"]:
        for seed in (233,9941):
            v=plan["cases"][k+"_0_"+str(seed)]
            frame,=paired.frames(dict(cases[k],spp=1024),seed,ROOT/"target/r7/rough")
            assert all(frame[f]==v[f] for f in ["objects","camera","lights","world","units"])
    return {k:dict(cases[k],spp=1024) for k in NAMES}


def run(cases):
    runner.check_lease()
    runner.BIN=CANDIDATE
    runner.RENDERER=PATCH
    # product6 and the two historical core cases both have zero clamp and no blur.
    # Use only the product film. No synthetic control or new official score.
    formal=(233,9941)
    allseeds=formal+SEEDS
    frames=recheck.replay(cases,"product6",allseeds)
    isolate.SEEDS=allseeds
    core=[isolate.metal(binary,CORE,cases,"product6") for binary in [LEGACY,CANDIDATE]]
    rows=[]
    per_seed=[]
    old=index(recheck.OLD/"r6.csv")
    new=index(OUT/"separated/r6.csv")
    scan=index(OUT/"separated/scan.csv")
    for k in cases:
        ref,before,after=frames[k]
        for name,x in [("cycles",ref),("r9",before),("candidate",after),
                        ("core-r9",core[0][k]),("core-candidate",core[1][k])]:
            for seed,film in zip(allseeds,x,strict=True):
                per_seed.append(dict(case=k,engine=name,seed=seed,mean=film.mean(),
                    peak=film.mean(2).max(),sha256=sha256(film.tobytes()).hexdigest()))
            if name=="cycles": continue
            for group,s in [("original",slice(0,2)),("extra",slice(2,None))]:
                a,b=x[s],ref[s]
                d=(a-b).mean(0)
                norm=np.linalg.norm(b.mean(0))
                spatial=100*np.linalg.norm(d)/norm
                energy=100*d.mean()/b.mean()
                if group=="original":
                    if name in ("r9","candidate"):
                        score=(old if name=="r9" else new)[k,]
                        assert abs(spatial-float(score["nrmse_pct"]))<2e-4
                    elif k in ("r4324","r10265"):
                        field="r9_nrmse_pct" if name=="core-r9" else "nrmse_pct"
                        assert abs(spatial-float(scan[k,][field]))<2e-4
                sig=100*np.sqrt((a-b).var(axis=0,ddof=1).sum()/len(a))/norm
                se=100*(a-b).mean((1,2,3)).std(ddof=1)/(len(a)**.5*b.mean())
                sq=(d*d).sum(2)
                peak=float(sq.max()/sq.sum()) if sq.sum() else 0
                y0,x0=np.unravel_index(np.argmax(sq),sq.shape)
                rows.append(dict(case=k,engine=name,group=group,seeds=len(a),spp=1024,
                    energy_pct=energy,energy_se_pp=se,nrmse_pct=spatial,spatial_noise_pct=sig,
                    peak_error_share_pct=100*peak,y=y0,x=x0))
                print(k,name,group,round(energy,4),round(spatial,4),round(sig,4))
    save(OUT/"exchange.csv",rows)
    save(OUT/"exchange-seeds.csv",per_seed)


if __name__=="__main__":
    cases=inputs()
    if "check" in sys.argv: print(list(cases))
    else: run(cases)
