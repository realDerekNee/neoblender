"""Break out both Italian Flat diagnostic seeds. Do not trim bright values."""
from pathlib import Path
import sys,json,csv,hashlib
import numpy as np
sys.path.insert(0,'bench/production')
from compare_probes import buffers
z=Path(__file__).resolve().parent
f=z/'cloth'
base=Path('target/production/flat/int11')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def js(p):return json.loads(p.read_text())
cy=js(base/'cycles_probe32.json')
assert cy['spp']==32 and cy['seeds']==[42,83] and cy['ref'] and not cy['denoise']
rows=[]
for r in csv.DictReader((f/'micro.csv').open()):
    tag='micro7_'+r['material'].replace(' ','_')
    m=js(f/f'{tag}.json')
    x,y,w,h=map(int,[r[k] for k in ('x','y','w','h')])
    assert m['head']==(z/'revision.txt').read_text().strip()
    assert m['job']['region']==[x,y,w,h] and (w,h)==(80,80)
    for k in ['controls','source_controls','path_limits','seeds','applied_profile']:
        assert m['record'][k]==cy[k],k
    assert m['record']['denoiser']=='none' and m['record']['device']=='metal'
    assert abs(m['record']['exposure']-cy['exposure'])<1e-6
    for i,seed in enumerate(cy['seeds']):
        c=base/f'cycles_probe32-{i}.aov';n=base/f'{tag}-{i}.aov'
        assert (sha(n),sha(c))==(m['sha'][i],m['sha'][5+i])
        a=buffers(c)[:,y:y+h,x:x+w].astype(float)
        b=buffers(n).astype(float)
        assert a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all()
        bias=100*(b[0].mean()/a[0].mean()-1)
        assert abs(bias-float(r[f'seed{seed}_pct']))<1.e-6
        for engine,u in [('cycles',a),('r7',b)]:
            l=u[0].mean(2)
            rows.append(dict(material=r['material'],seed=seed,engine=engine,pixels=l.size,mean=l.mean(),median=np.median(l),
                p95=np.quantile(l,.95),p99=np.quantile(l,.99),maximum=l.max(),top1pct_energy=100*np.sort(l.ravel())[-64:].sum()/l.sum(),
                albedo_mean=u[1].mean(),normal_mean=u[2].mean()))
with (f/'seeds.csv').open('w') as out:
    w=csv.DictWriter(out,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
for r in rows: print(r['material'],r['seed'],r['engine'],*[round(r[k],5) for k in ('mean','median','p99','maximum','top1pct_energy')])
