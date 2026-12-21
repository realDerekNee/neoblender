"""Independently reconstruct the area-weighted camera sample counts in the opt-in trials."""
from pathlib import Path
import json,csv,statistics as st,math
from adaptive_dispatch19 import audit_dispatch
r=Path(__file__).resolve().parent
def read(f):return json.loads(f.read_text())
rows=[]
for label,name in [('adaptiveClass','density'),('adaptiveLone','candidate')]:
    base=r/'evidence'/label
    if not (base/'manifest.json').exists():continue
    ticket=read(base/'manifest.json')
    if ticket['rc']:continue
    controls=[]
    for i,seed in enumerate([17431,7927],1):
        q=read(base/f'quality-{i}.json')
        p=read(base/f'post{i}/result.json')['result']
        t=p['trace']
        assert q['tree']==read(r/f'builds/{name}.json')['tree'] and q['diagnostic']
        assert q['seed']==seed and ticket['owner']==q['owner']
        assert q['reference']==read(base/f'reference-{i}.json')['target']
        assert q['cap']==t['spp']==32 and t['metal_rt'] and t['noisy_guides'] and t['denoise_guides']
        a=t['adaptive']
        assert a['tile']==8 and a['pilot']==4 and math.isclose(a['target'],.08,abs_tol=1e-6)
        assert all(min(x['histogram'])>=0 and len(x['histogram'])==33 and sum(x['histogram'])==t['width']*t['height'] for x in a['frames'])
        frame_stats=audit_dispatch(t,[x['max']//t['sample_group'] for x in a['frames']])
        def avg(x):
            h=x['histogram']
            used=[s for s,n in enumerate(h) if n]
            assert min(used)==x['min'] and max(used)==x['max'] and min(used)>=4
            spp=sum(n*s for s,n in enumerate(h))/sum(h)
            assert abs(spp-x['mean'])<1e-9
            return spp
        means=list(map(avg,a['frames']))
        assert q['warm']==st.median(q['ms'][1:]) and q['cy_warm']==st.median(q['cy_ms'][1:])
        n,c=q['neo'],q['cycles']
        assert q['quality']==(n['noise_pct']<=c['noise_pct'] and all(abs(z['bias_pct'])<=2 and z['worst_pct']<=3 for z in (n,c)))
        row=dict(scene=q['scene'],label=label,ticket=q['owner'],tree=q['tree'],seed=seed,spp=means[-1],cap_pct=100*a['frames'][-1]['histogram'][32]/(t['width']*t['height']),
          ms=q['warm'],cy_ms=q['cy_warm'],trace_ms=st.median(t['trace_ms'][1:]),filter_ms=st.median(t['denoise_ms'][1:]),
          noise=n['noise_pct'],cy_noise=c['noise_pct'],bias=n['bias_pct'],rgb=n['worst_pct'],cy_bias=c['bias_pct'],cy_rgb=c['worst_pct'],
          longest=max(x['longest'] for x in frame_stats),pass_pair=q['quality'])
        rows.append(row);controls.append(q['reference'])
        print(q['scene'],seed,*[round(row[col],3) for col in ['spp','cap_pct','ms','cy_ms','trace_ms','filter_ms','noise','cy_noise','bias','rgb','longest']],q['quality'])
    assert controls[0]==controls[1]
if rows:
    with (r/'adaptive.csv').open('w') as f:
        c=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        c.writeheader();c.writerows(rows)
