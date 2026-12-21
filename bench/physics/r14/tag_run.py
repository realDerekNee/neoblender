"""Audit an unchanged estimator with taps and reductions. All means are per-pixel, not path-weighted."""
from sample import *
from instrument import FIELDS
def tapped(cap,seeds,threshold=0,minimum=1,pad=None,transport=T):
    if pad is None:pad=cap//16+2 if threshold else 0
    with tempfile.TemporaryDirectory(dir=U) as td:
        a=launch("tags",cap,seeds,threshold,minimum,pad,transport,dict(AUDIT14_OUT=td))
        print("tags",cap,threshold,minimum,float(a.mean()),[p.name for p in Path(td).iterdir()][:3],flush=True)
        x=np.array([np.fromfile(Path(td)/f"tag-{s}.bin","<f4").reshape(69+2*pad,59+2*pad,len(FIELDS))[pad:69+pad,pad:59+pad] for s in seeds],dtype="d")
    n=x[...,33].copy()
    print("min/max n",n.min(),n.max(),flush=True)
    assert n.min()>=16 and n.max()<=cap and not (n%16).any() and not x[...,29].any()
    if not threshold:assert (n==cap).all()
    x/=n[...,None]
    x[...,33]=n
    assert np.isfinite(x).all()
    assert np.allclose(x[...,32],a.mean(axis=-1),atol=1e-6,rtol=2e-5)
    assert np.allclose(x[...,32],x[...,:8].sum(axis=-1),atol=1e-6,rtol=2e-5)
    return a,x
def run(label,tests,seeds):
    lease()
    state()
    rows=[]
    for test,cap,ui,m in tests:
        a,x=tapped(cap,seeds,ui,m)
        q=launch(0,cap,seeds,ui,m)
        err=np.abs(q-a)
        print("stock diff",np.mean(err),np.max(err),flush=True)
        assert np.max(err)<1e-4
        for k,seed in enumerate(seeds):
            t=x[k]
            n=t[...,33]
            mean=t.mean(axis=(0,1))
            rows.append(dict(test=test,seed=seed,cap=cap,adaptive=ui,minimum=m,stock=stats(q[k])["digest"],
                       tagged=stats(a[k])["digest"],max_error=float(err[k].max()),err=float(err[k].mean()),
                       n16=int((n==16).sum()),n32=int((n==32).sum()),ncap=int((n==cap).sum()),
                       **dict(zip(FIELDS,mean))))
        if label=="tag":
            np.savez_compressed(U/(test+".npz"),n=x[...,33].astype("<u2"),rgb=a,t=x[...,:24].astype("<f4"),
                        nonzero=np.rint(x[...,30]*x[...,33]).astype("<u2"))
        save(D/(label+".csv"),rows)
        state()
    lease()
if __name__=="__main__":
    t=[("early",320,.003,1),("fixed",320,0,1)]
    if sys.argv[1]=="test":
        run("taptest",t,SEEDS[:1])
    else:
        run("tag",t+[("pilot16",16,0,1),("floorAuto",320,.003,0),("floor128",320,.003,112),
                 ("floor192",320,.003,176),("fixed1024",1024,0,1)],SEEDS)
