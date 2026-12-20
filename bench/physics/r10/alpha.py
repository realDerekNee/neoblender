"""Localize the remaining fixed-seed score exchanges without changing a recorded score."""
from copy import deepcopy
from pathlib import Path
import sys
import numpy as np
from project import AUDIT, OUT, sha
from compare import save
from isolate import LEGACY, metal, runner


def cases():
    pool=runner.draw()
    for k in ("r4324","r3578"):
        orig=dict(pool[k],spp=1024)
        yield k+"_original",orig
        subject,=[n for n,x in orig["objects"].items() if x["material"]["alpha"]<1]
        for alpha in [1.,.5,0.]:
            v=deepcopy(orig)
            v["objects"][subject]["material"]["alpha"]=alpha
            yield k+"_alpha"+str(int(100*alpha)),v
        v=deepcopy(orig)
        del v["objects"]["side"]
        yield k+"_noSide",v
        v=deepcopy(orig)
        v["world"]=dict(preset="solid",strength=0,bg_color=[0.,0.,0.])
        yield k+"_noWorld",v
        for i,l in enumerate(orig["lights"]):
            v=deepcopy(orig)
            del v["lights"][i]
            yield k+"_remove"+str(i)+l["kind"]["type"],v
        v=deepcopy(orig)
        v["objects"]["side"]["material"]["roughness"]=.25
        yield k+"_matteSide",v


def run(sample):
    rows=[]
    for label,binary,env in [("r9",LEGACY,{}),("candidate",AUDIT/"p9256147e26",{}),
                              ("r9-fused",LEGACY,{"NB_WAVEFRONT":"0"}),("candidate-fused",AUDIT/"p9256147e26",{"NB_WAVEFRONT":"0"})]:
        new=metal(binary,env,sample,"product6")
        if label.startswith("r9"): ref=new
        for k,x in new.items():
            a,b=x.mean(0),ref[k].mean(0)
            diff=(a-b)**2
            den=np.sum(diff)
            ij=tuple(np.unravel_index(np.argmax(diff.sum(2)),diff.shape[:2]))
            rows.append(dict(case=k,engine=label,binary=sha(binary),mean=a.mean(),peak=a.mean(2).max(),
                nrmse_vs_r9=100*np.linalg.norm(a-b)/np.linalg.norm(b),y=ij[0],x=ij[1],
                peak_error_share_pct=100*diff[ij].sum()/den if den>0 else 0,
                neo_at_peak=a[ij].mean(),r9_at_peak=b[ij].mean()))
        print(label,len(sample),flush=True)
    save(OUT/"alpha-variants.csv",rows)


if __name__=="__main__":
    sample=dict(cases())
    if "check" in sys.argv:
        assert all(k.isascii() and k.isidentifier() for k in sample)
        print(len(sample))
    else: run(sample)
