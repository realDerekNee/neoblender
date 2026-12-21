"""Recompute the achieved sample distribution and validate bands, packed sparse tail and all display regions."""
import csv,json,statistics as st,sys,math,hashlib
from pathlib import Path
from panels20 import verify
from adaptive_dispatch20 import audit_dispatch
r=Path(__file__).resolve().parent
def read(f):return json.loads(f.read_bytes())
rows=[]
for label,orig in [('adaptiveBarca','barcaC'),('adaptiveLone','loneC')]:
    d=r/'evidence'/label
    if not (d/'manifest.json').exists():continue
    m=read(d/'manifest.json')
    if m['rc']:continue
    verify(label)
    det=read(r/f'detail-{label}.json')
    assert det['owner']==m['owner']
    for i,seed in enumerate([17431,7927],1):
        q=read(d/f'quality-{i}.json')
        t=read(d/f'post{i}/result.json')['result']
        assert q['seed']==seed and q['cap']==48 and q['owner']==m['owner'] and q['diagnostic']
        assert q['reference']==read(r/f'evidence/{orig}/reference-{i}.json')['target']
        trace=t['trace'] if 'trace' in t else next(iter(t['layer_traces'].values()))
        assert trace['spp']==48 and trace['noisy_guides'] and trace['metal_rt']
        a=trace['adaptive']
        assert abs(a['target']-.17)<1e-6 and a['tile']==8 and a['filter']=='inverse_cdf' and not trace['shared_filter']
        receipts=audit_dispatch(trace)
        for stats,f in zip(receipts,a['frames'],strict=True):
            assert len(f['histogram'])==49 and sum(f['histogram'])==trace['height']*trace['width']
            assert abs(f['mean']-sum(j*n for j,n in enumerate(f['histogram']))/sum(f['histogram']))<1e-9
            rows.append(dict(label=label,scene=q['scene'],seed=seed,ticket=m['owner'],tree=q['tree'],ms=q['warm'],cy_ms=q['cy_warm'],noise=q['neo']['noise_pct'],cy_noise=q['cycles']['noise_pct'],bias=q['neo']['bias_pct'],rgb=q['neo']['worst_pct'],linear=q['quality'],detail=det['local_pass'],expected=det['expected'],**stats))
        print(label,seed,round(q['warm'],2),round(q['cy_warm'],2),round(q['neo']['noise_pct'],4),round(q['cycles']['noise_pct'],4),round(q['neo']['bias_pct'],3),q['quality'],round(f['mean'],2),stats['packed'],det['local_pass'],det['expected'])
if rows:
    with (r/'adaptive.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader();w.writerows(rows)
