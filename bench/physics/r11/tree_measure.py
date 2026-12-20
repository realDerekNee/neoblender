"""Decompose the paired difference on the untouched r3921, then vary only the proposal."""
import hashlib
import sys
import numpy as np
from tree_probe import BINARY, REV, REPORT
from drive import Run, lease, sha, dump
from compare import js, index, save


def measure():
    lease()
    run=Run(REV)
    m=js(REPORT/"probe.json")
    assert m["diagnostic"]==sha(BINARY) and m["production"]==sha(run.binary)
    run.valid()
    import recheck
    sys.path.insert(0,str(REPORT.parents[2]/"r10"))
    import isolate
    seeds=recheck.SEEDS
    isolate.SEEDS=isolate.paired.SEEDS=seeds
    scene={"r3921":dict(isolate.runner.draw()["r3921"],spp=1024)}
    assert isolate.runner.BIN==run.binary
    existing=index(REPORT.parents[2]/"r10/measurements/r3921-tree-seeds.csv",("use_light_tree","engine","seed"))
    def get(opt,role="product",bin=BINARY):
        return isolate.metal(bin,{"NB_WAVEFRONT":"0",**opt},scene,role)["r3921"].astype(float)
    def trial(opt,bin=BINARY): return [get(opt,role,bin) for role in ("product","control")]
    def means(x): return x.mean(axis=(1,2,3))
    def clip(a,b): return 100*(1-means(a)/means(b))
    def sem(x): return float(x.std(ddof=1)/len(x)**.5)
    def error(a,b): return float(np.max(np.abs(a-b)))
    on,off=[recheck.replay(scene,role,seeds)["r3921"] for role in ("product","control")]
    x,y=on[2],off[2]
    ref_a,ref_b=on[0],off[0]
    reference=100*(1-ref_a.mean()/ref_b.mean())
    for i,seed in enumerate(seeds):
        digest=hashlib.sha256(ref_a[i].tobytes()+ref_b[i].tobytes()).hexdigest()
        assert digest==existing["True","cycles",str(seed)]["digest"]
    fuse_a,fuse_b=trial({},run.binary)
    a,b=trial({})
    validation=dict(unmodified_mean=float(x.mean()),control_mean=float(y.mean()),cycles_clipping_pct=reference,
        paired_gap_pp=float(100*(1-x.mean()/y.mean())-reference),
        paired_gap_se_pp=sem(clip(x,y)-clip(ref_a,ref_b)),
        native_vs_fused=[error(u,v) for u,v in [(x,fuse_a),(y,fuse_b)]],
        fused_vs_probe=[error(u,v) for u,v in [(a,fuse_a),(b,fuse_b)]])
    print("controls",validation,flush=True)
    assert max(validation["native_vs_fused"]+validation["fused_vs_probe"])<1e-4
    loss=[get({"R11_METER":str(code)}).mean(axis=(1,2)) for code in range(1,6)]
    sources,bounces,freq,masses,materials=loss
    overall=100*(means(b)-means(a))/means(b)
    def pp(t): return 100*t/(3*means(b)[:,None])
    close=error(overall,pp(sources).sum(1))
    print("source",pp(sources).mean(0),"depth",pp(bounces).mean(0),"event",freq.mean(0),"mass",pp(masses).mean(0),
          "surface",pp(materials).mean(0),"closure",close,flush=True)
    assert close<.002
    for alternative in (bounces,masses,materials):
        assert error(pp(alternative).sum(1),pp(sources)[:,1])<.002
    validation["max_closure_error_pp"]=close
    rows=[]
    norm=100/(3*b.mean())
    for title,labels,values in [
          ("path",["BSDF-hit","area-NEE","environment-NEE"],sources),
          ("area-depth",["first-indirect","second-indirect","deeper"],bounces),
          ("area-probability",["below-10%","10%-30%","at-least-30%"],masses),
          ("area-receiver",["transmission","side","floor"],materials)]:
        for col,label in enumerate(labels):
            rows.append(dict(group=title,component=label,loss_pp=values[:,col].mean()*norm,
                share_pct=100*values[:,col].mean()/sources.sum(1).mean(),se_pp=sem(pp(values)[:,col])))
    validation.update(clipped_area_events_per_million_samples=freq[:,0].mean()*1e6,
        mean_lamp_probability=freq[:,1].sum()/freq[:,0].sum(),
        loss_weighted_lamp_probability=freq[:,2].sum()/sources[:,1].sum(),
        observation_count=len(seeds)*1024*16*16,area_clip_count=int(round(freq[:,0].sum()*1024*16*16)))
    save(REPORT/"breakdown.csv",rows)
    save(REPORT/"per-seed.csv",[dict(seed=seed,neo_mean=means(x)[i],neo_control=means(y)[i],
         cycles_mean=means(ref_a)[i],cycles_control=means(ref_b)[i],gap_pp=(clip(x,y)-clip(ref_a,ref_b))[i],
         hit=pp(sources)[i,0],lamp=pp(sources)[i,1],env=pp(sources)[i,2],depth1=pp(bounces)[i,0],
         depth2=pp(bounces)[i,1],deeper=pp(bounces)[i,2],lamp_events=freq[i,0]*1024*16*16,
         mean_lamp_p=freq[i,1]/freq[i,0],loss_weighted_p=freq[i,2]/sources[i,1])
         for i,seed in enumerate(seeds)])
    dump(REPORT/"validation.json",validation)
    table=[]
    def add(name,value,clamped,plain):
        stats=recheck.summary(clamped,ref_a,plain,ref_b)
        row=dict(test=name,value=value,seeds=len(seeds),spp=1024,
            cycles_loss_pct=reference,neo_loss_pct=100*(1-clamped.mean()/plain.mean()),
            gap_se_pp=sem(clip(clamped,plain)-clip(ref_a,ref_b)),
            control_delta_pct=100*(plain.mean()/ref_b.mean()-1),**stats)
        table.append(row)
        print(name,value,row["neo_loss_pct"],stats["clip_gap_pp"],flush=True)
    add("unchanged",1,x,y)
    for v in [.05,.1,.2,.33333333,.5,.667,.8,.9]:
        add("fixed_lamp_probability",v,*trial({"R11_MASS":str(v)}))
    for factor in [.125,.25,.5,2.]:
        add("environment_weight_factor",factor,*trial({"R11_ENV":str(factor)}))
    for q in [.3,.5,.7]:
        add("same_rays_clip_only",q,get({"R11_SOURCE":str(q)}),b)
    save(REPORT/"interventions.csv",table)
    lease()


if __name__=="__main__":
    if not __debug__: raise RuntimeError("assertions required")
    measure()
