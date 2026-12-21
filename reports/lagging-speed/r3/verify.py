"""Offline verification of the exported R3 tables, with no GPU work. Optional local film check."""
from collections import defaultdict
from pathlib import Path
from statistics import median
from math import exp,log,isclose
import csv,hashlib,json,sys
ROOT=Path(__file__).resolve().parent
def rows(name):
    with (ROOT/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))
def close(a,b):
    assert isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-8),(a,b)
def check_gate(x,c):
    return float(x['noise_pct'])<=float(c['noise_pct']) and all(
        abs(float(r['bias_pct']))<=2 and float(r['worst_pct'])<=3 for r in (x,c))
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def films(base,group):
    import numpy as np
    code=group[0]['code']
    name=dict(p='perfume_glass-small',s='speaker_light',h='phone_dark',c='classroom',m='monster',w='water')[code]
    path=base/(name+'.npy')
    assert digest(path)==group[0]['reference_sha']
    ref=np.load(path,allow_pickle=False).astype(float)
    assert np.isfinite(ref).all()
    for row in group:
        at=base/row['batch']/code/row['run']
        path,=[p for p in at.iterdir() if p.suffix in ('.rgb','.f32')]
        assert digest(path)==row['linear_sha']
        im=np.fromfile(path,dtype='<f4').reshape(ref.shape)
        assert np.isfinite(im).all()
        err=im-ref
        avg=err.mean((0,1))
        close(row['noise_pct'],100*np.sqrt(np.mean((err-avg)**2)/np.mean(ref**2)))
        close(row['bias_pct'],100*err.mean()/ref.mean())
        close(row['worst_pct'],100*np.max(np.abs(avg/ref.mean((0,1)))))
def main(base=None):
    leases={x['ticket']:x for x in rows('leases')}
    assert all(0<float(l['held_seconds'])<600 for l in leases.values())
    sets=defaultdict(list)
    for f in rows('frames'):sets[f['ticket']].append(f)
    assert set(sets)=={t for t,l in leases.items() if l['scored']=='True'}
    seen=set()
    for ticket,group in sets.items():
        lease=leases[ticket]
        assert lease['outcome']=='accepted'
        for field in ['other_start','other_during','other_end']:assert json.loads(lease[field])==[]
        assert len({(z['reference_sha'],z['batch'],z['code']) for z in group})==1
        c,=[z for z in group if z['arm']=='Cycles']
        neo=sorted([z for z in group if z['arm']!='Cycles'],key=lambda v:int(v['run'][1:3]))
        assert [int(z['run'][1:3]) for z in neo]==list(range(len(neo)))
        sides=sorted(set(z['arm'] for z in neo))
        times=len(neo)//(2*len(sides))
        assert times>=2 and [z['arm'] for z in neo]==sides*times+sides[::-1]*times
        for f in group:
            wall=json.loads(f['series'])
            assert min(wall)>0 and len(f['linear_sha'])==64
            close(wall[-1],f['last_wall_ms'])
            close(max(wall) if f['code']=='w' else median(wall),f['wall_ms'])
            assert check_gate(f,c)==(f['passes']=='True')
        if base:films(base,group)
        for ia,a in enumerate(sides[:-1]):
            for b in sides[ia+1:]:
                seen.add((ticket,a+b))
                summary,=[x for x in rows('pairs') if x['ticket']==ticket and x['arms']==a+b]
                x,y=[[z for z in neo if z['arm']==side] for side in (a,b)]
                assert len(x)==len(y)==int(summary['count']) and [z['seed'] for z in x]==[z['seed'] for z in y]
                assert all(check_gate(z,c) for z in y)==(summary['passes_B']=='True')
                assert sum(u['linear_sha']==v['linear_sha'] for u,v in zip(x,y))==int(summary['same'])
                for key,name in [('wall_ms','warm_ms'),('trace_ms','trace_ms'),('denoise_ms','denoise_ms')]:
                    ratios=[float(v[key])/float(u[key]) for u,v in zip(x,y)]
                    close(summary[name+'_median_pct'],100*(median(ratios)-1))
                    for sub,rs in [('forward',ratios[:times]),('reverse',ratios[times:]),('geo',ratios)]:
                        close(summary[name+'_'+sub+'_pct'],100*(exp(sum(map(log,rs))/len(rs))-1))
    assert len(seen)==len(rows('pairs'))
    print(len(sets),'tickets,',sum(map(len,sets.values())),'timed outputs,',len(seen),'contrasts verified')
if __name__=='__main__':main(Path(sys.argv[1]) if len(sys.argv)>1 else None)
