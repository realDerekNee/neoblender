"""Measure all R5 nonblack, static, fog-free single-tiny-area plus HDR setups."""
import sys
import numpy as np
from tree_probe import BINARY, REV, REPORT
from drive import Run, sha, lease
from compare import js, read, save


def run():
    lease()
    v=Run(REV)
    v.valid()
    assert js(REPORT/"probe.json")["diagnostic"]==sha(BINARY)
    import recheck
    sys.path.insert(0,str(REPORT.parents[2]/"r10"))
    import isolate
    seeds=recheck.SEEDS[:8]
    isolate.SEEDS=isolate.paired.SEEDS=seeds
    group={r["case"]:r for r in read(v.outputs/"r5.csv") if r["lights"]=="tiny" and r["hdri"]!="-"
           and r["motion"]==r["fog"]=="0" and r["status"]!="black-both"}
    assert len(group)==14 and "r3921" in group
    corpus=isolate.runner.draw()
    scenes={k:dict(corpus[k],spp=1024) for k in group}
    assert all(len(s["lights"])==1 and s["world"]["pattern"]=="loft" for s in scenes.values())
    on,off=[recheck.replay(scenes,role,seeds) for role in ("product","control")]
    def shot(role,opt):
        return isolate.metal(BINARY,dict(NB_WAVEFRONT="0",**opt),scenes,role)
    rows=[]
    for name,opt in [("unchanged",{}),("environment_half",{"R11_ENV":"0.5"}),("lamp_80pct",{"R11_MASS":"0.8"})]:
        a,b=[shot(role,opt) for role in ("product","control")]
        for k,r in group.items():
            reference=on[k][0],off[k][0]
            x,y=a[k].astype(float),b[k].astype(float)
            old=recheck.summary(on[k][2],reference[0],off[k][2],reference[1])
            stats=recheck.summary(x,reference[0],y,reference[1])
            if name=="unchanged":
                print(k,stats["clip_gap_pp"],old["clip_gap_pp"],flush=True)
            rows.append(dict(case=k,trial=name,node=r["node"],side=r["side"],roughness=r["roughness"],
                seeds=len(seeds),spp=1024,cycles_loss_pct=100*(1-reference[0].mean()/reference[1].mean()),
                neo_loss_pct=100*(1-x.mean()/y.mean()),native_gap_pp=old["clip_gap_pp"],
                native_energy_pct=old["delta_pct"],native_spatial_pct=old["nrmse_pct"],**stats))
        batch=[r for r in rows if r["trial"]==name]
        print(name,len(batch),sum(bool(r["passed"]) for r in batch),
              [r["case"] for r in batch if not r["passed"]],flush=True)
        lease()
    save(REPORT/"neighbors.csv",rows)


if __name__=="__main__":
    if not __debug__: raise RuntimeError("assertions required")
    run()
