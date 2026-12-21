"""Offline matched-prefix replay. No rendering. Every stop map comes from the measured WF kernel."""
from sample import *
from collections import Counter

def collect():
    state()
    archive={}
    for key,code in [("early","a"),("fixed","f"),("floorAuto","auto"),("floor128","m128"),("floor192","m192"),("fixed1024","long")]:
        with np.load(U/(key+".npz"),allow_pickle=False) as z:
            archive["n_"+code]=z["n"]
            archive[code]=z["rgb"]
    with (D/"mini-regions.csv").open() as log:mini=list(csv.DictReader(log))
    post=[]
    for seed in SEEDS[:2]:
        p=U/f"post-{seed}.f32"
        m=next(i for i in mini if i["region"]=="dark" and i["cap"]=="320" and i["seed"]==str(seed))
        assert sha(p)==m["raw"]
        x=np.fromfile(p,"<f4").reshape(720,1280,3)[393:462,619:678].copy()
        assert x.mean(dtype="d")==float(m["linear_mean"])
        post.append(x)
    archive["post"]=np.array(post)
    archive["ref"]=ref()
    archive["seeds"]=np.array(SEEDS)
    for key in ("prefix","stop","ring","score"):
        archive[key]=[]
    for k,seed in enumerate(SEEDS):
        with np.load(U/f"paths-{seed}.npz",allow_pickle=False) as v:
            for key in ("prefix","stop","ring","score"):
                a=v[key]
                if key=="prefix":a=a.mean(axis=-1,dtype="d").astype("<f4")
                archive[key].append(a)
            for name in ("y","x","i","code","value"):
                archive[f"{name}{k}"]=v[name]
    for key in ("prefix","stop","ring","score"):archive[key]=np.asarray(archive[key])
    np.savez_compressed(D/"roi.npz",**archive)
    return archive

def pick(q,n):
    return np.take_along_axis(q,(n.astype(int)//16-1)[...,None],axis=-1)[...,0].astype("d")
def tables(v):
    ref1=v["ref"].mean(axis=-1,dtype="d")
    truth=ref1.mean()
    a=v["a"].mean(axis=-1,dtype="d")
    f=v["f"].mean(axis=-1,dtype="d")
    n=v["n_a"].astype(int)
    prefix=v["prefix"]
    self_select=pick(prefix,n)
    print("max replay errors",abs(f-prefix[...,-1]).max(),abs(a-self_select).max(),flush=True)
    assert np.max(np.abs(f-prefix[...,-1]))<1e-5 and np.max(np.abs(a-self_select))<1e-5
    first=n==16
    assert np.array_equal(first,v["stop"])
    print("first-stop/blank neighbourhood",first.sum(),(~v["ring"]).sum(),(first&v["ring"]).sum())
    assert (first&v["ring"]).sum()==0
    nrows=[]
    for k,seed in enumerate(SEEDS):
        for label,m in [("first",first[k]),("later",(n[k]>16)&(n[k]<320)),("cap",n[k]==320),("all",n[k]>0)]:
            def cv(x):return float(x[m].mean()) if m.any() else 0.
            nrows.append(dict(seed=seed,stop=label,pixels=int(m.sum()),spp=cv(n[k]),
                 early=cv(a[k]),fixed=cv(f[k]),pilot=cv(prefix[k,:,:,0].astype("d")),reference=cv(ref1),
                 mini=cv(v["post"][k].mean(axis=-1,dtype="d")) if k<2 else "",
                 error_sum=float((f[k]-a[k])[m].sum()),early16_same=int(np.sum(m&(v["score"][k]<.015))),
                 missed=int(np.sum(m&~v["ring"][k])),replay_error=float(np.max(np.abs(a[k]-self_select[k])))))
    pairs=[]
    for j,seed in enumerate(SEEDS):
        for k,b in enumerate(SEEDS):
            x=pick(prefix[k],n[j])
            pairs.append(dict(stop_seed=seed,color_seed=b,independent=int(k!=j),spp=float(n[j].mean()),
                  mean=float(x.mean()),bias=float(100*(x.mean()/truth-1)),rmse=float(np.sqrt(np.mean((x-ref1)**2)))))
    seq=[]
    for k,seed in enumerate(SEEDS):
        y,x,i,code,w=[v[f"{name}{k}"] for name in ("y","x","i","code","value")]
        selected=i<n[k,y,x]
        assert np.max(w)<10.0001 and np.min(w)>.1
        for name in sorted(set(code)):
            take=code==name
            good=take&selected
            ctrl=take&~selected
            pickn=n[k,y,x]
            seq.append(dict(seed=seed,path=str(name),hits=int(take.sum()),seen=int(good.sum()),
                      missed=int(ctrl.sum()),missed_first=int((ctrl&(pickn==16)).sum()),
                      fixed=float(w[take].sum()/(320*4071)),early=float((w[good]/pickn[good]).sum()/4071)))
    # Fixed allocation with the exact same total number of draws. Independently
    # assign the extra 16-sample block to a deterministic permutation of pixels.
    equal=[]
    for k,seed in enumerate(SEEDS):
        groups,rem=divmod(int(n[k].sum()//16),4071)
        alloc=np.full(4071,groups,dtype=int)
        alloc[np.random.default_rng(240217).permutation(4071)[:rem]]+=1
        chosen=(alloc*16).reshape(69,59)
        assert chosen.sum()==n[k].sum()
        fixed_cost=pick(prefix[k],chosen)
        equal.append(dict(seed=seed,total=int(chosen.sum()),lo=int(chosen.min()),hi=int(chosen.max()),high=rem,
                          mean=float(fixed_cost.mean()),bias=float(100*(fixed_cost.mean()/truth-1)),
                          rmse=float(np.sqrt(np.mean((fixed_cost-ref1)**2)))))
    return {"cohorts":nrows,"pairs":pairs,"paths":seq,"samecost":equal}

if __name__=="__main__":
    arc=collect()
    for name,rows in tables(arc).items():save(D/(name+".csv"),rows)
    state()
