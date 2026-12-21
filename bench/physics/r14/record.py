"""Save compact, per-seed sufficient statistics from fixed 320 only. No full frame or ideal-guide pass."""
from sample import *

SYMS="0AXRITaxritDGM"
def label(rec):
    lo,hi,bits,n=map(int,rec)
    word=lo+(hi<<32)
    if n!=1:return f"unresolved_{n}"
    return "".join(SYMS[(word>>(4*i))&15] for i in range(bits>>8))+"_"+["other","lamp","env","mesh"][bits&255]
def capture():
    lease()
    state()
    fixed={int(r["seed"]):r for r in csv.DictReader((D/"curves.csv").open())
                 if r['test']=="fixed" and r['spp']=="320"}
    checks=[]
    for seed in SEEDS:
        with tempfile.TemporaryDirectory(dir=U) as td:
            x=launch("sequence",320,[seed],0,1,2,more=dict(AUDIT14_OUT=td))[0]
            raw=np.fromfile(Path(td)/f"tag-{seed}.bin","<u4").reshape(73,63,320,7)
        assert np.max(raw[...,6])<65536
        rgb=raw[...,:3].view("<f4")
        assert np.isfinite(rgb).all()
        r=rgb[2:-2,2:-2]
        err=np.max(np.abs(np.mean(r,axis=-2,dtype="d")-x))
        assert err<1e-5,err
        digest=stats(x)["digest"]
        assert digest==fixed[seed]["digest"],(digest,fixed[seed]["digest"])
        # Reconstruct the exact first split on a complete neighbourhood in full-film coordinates.
        a=np.array([(i&0xaaaaaaaa).bit_count()&1 for i in range(16)],dtype=bool)
        c=rgb[:,:,:16,:].sum(axis=2)
        h=rgb[:,:,:16,:][:,:,a,:].sum(axis=2)
        score=np.abs(c-2*h).sum(axis=-1)/16/(1.e-4+np.sqrt(np.maximum(c.sum(axis=-1)/16,0)))
        dilate=lambda z: np.lib.stride_tricks.sliding_window_view(z,(3,3))[1:-1,1:-1].max(axis=(-2,-1))
        stop=dilate(score)<.015
        strong=rgb.mean(axis=-1)>.1
        ring=dilate(strong[:,:,:16].any(axis=-1))
        signal=strong[2:-2,2:-2]
        coords=np.nonzero(signal)
        values=r[coords].mean(axis=-1,dtype="d")
        records=raw[2:-2,2:-2, :,3:][coords]
        codes=np.array([label(t) for t in records])
        # Archive all 20 linear-RGB prefix means in memory-efficient form.
        blocks=r.reshape(69,59,20,16,3).sum(axis=3,dtype="d")
        prefix=(blocks.cumsum(axis=2)/(16*np.arange(1,21))[None,None,:,None]).astype("<f4")
        checks.append(dict(seed=seed,digest=digest,max_error=float(err),peak=float(r.max()),
                   mean=float(r.mean(dtype="d")),strong=len(values),strong_mean=float(values.mean()),
                   strong_min=float(values.min()),strong_max=float(values.max()),strong_sum=float(values.sum()),
                   stop=int(stop.sum()),noRingHit=int((~ring).sum()),zeroStrong=int((~signal.any(axis=2)).sum())))
        print(seed,checks[-1],np.unique(codes)[:5],flush=True)
        np.savez_compressed(U/f"paths-{seed}.npz",prefix=prefix,y=coords[0],x=coords[1],i=coords[2],
                            value=values,code=codes,stop=stop,ring=ring,score=score[2:-2,2:-2])
        save(D/"sequence.csv",checks)
        state()
    lease()
if __name__=="__main__":capture()
