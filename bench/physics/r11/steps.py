"""Fixed budgets on each intermediate render probe, with common Cycles CPU frames."""
import hashlib,sys
from pathlib import Path
import numpy as np
from drive import Run,lease,compile_probe,sha,footprint
from compare import save

def compile_one(v):
    if not v.binary.exists():
        compile_probe(v.rev,v.src,v.binary)
    assert v.binary.with_suffix(".sha").read_text().strip()==v.rev
    if v.record.exists():
        v.valid()

def replay(runs,key,targets,mode):
    lease()
    final=runs[-1]
    import recheck
    from random10 import runner
    import isolate
    assert runner.BIN==final.binary and Path(recheck.__file__).parent.name=="r10"
    seeds=(233,9941) if mode=='official' else recheck.SEEDS
    isolate.SEEDS=isolate.paired.SEEDS=seeds
    original=runner.draw()
    rows=[]
    for spp in ([64,1024] if mode=='official' else [1024]):
        cases={k:dict(original[k],spp=spp) for k in targets}
        a,b=runner.PROFILES[key]
        first=recheck.replay(cases,a,seeds)
        second=recheck.replay(cases,b,seeds)
        for v in runs:
            assert v.binary.with_suffix(".sha").read_text().strip()==v.rev
            if v.record.exists(): v.valid()
            if v.rev!=final.rev:
                on=isolate.metal(v.binary,{},cases,a)
                off=isolate.metal(v.binary,{},cases,b)
            for k in cases:
                y=first[k][0]
                y0=second[k][0]
                if v.rev!=final.rev: x,x0=on[k],off[k]
                else: x,x0=first[k][2],second[k][2]
                assert np.isfinite([x,x0,y,y0]).all()
                def digest(m,n):
                    return hashlib.sha256(m.astype('<f8').tobytes()+n.astype('<f8').tobytes()).hexdigest()
                rec=dict(profile=key,case=k,spp=spp,seeds=len(seeds),commit=v.rev,
                         **recheck.summary(x,y,x0,y0),on=x.mean(),off=x0.mean(),cycles=y.mean(),control=y0.mean(),
                         binary=sha(v.binary),render_pair=digest(x,x0),cycles_pair=digest(y,y0))
                rows.append(rec)
                print(v.key,k,spp,'%.4f %.4f %.4f'%(rec['delta_pct'],rec['nrmse_pct'],rec['clip_gap_pp']),rec['passed'],flush=True)
            lease()
    save(final.outputs/(key+'-steps-'+mode+'.csv'),rows)

if __name__=='__main__':
    action,commits,*args=sys.argv[1:]
    runs=[Run(r) for r in commits.split(',')]
    footprint()
    if action=='compile':
        for v in runs: compile_one(v)
    else:
        assert action in ('official','independent')
        replay(runs,args[0],args[1:],action)
    footprint()
