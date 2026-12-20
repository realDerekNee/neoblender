"""Use only admitted timings in the 10x gap ranking. A matched depth is a separate diagnostic."""
from pathlib import Path
import csv, json, statistics
o=Path(__file__).resolve().parent
def rows(name):
    f=o/name
    return list(csv.DictReader(f.open())) if f.exists() else []
def write(path,rr):
    if not rr:return
    with (o/path).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rr[0],lineterminator='\n');w.writeheader();w.writerows(rr)
qualified=[]
for r in rows('summary.csv'):
    if r['qualified']!='True':
        assert not r['speedup']
        continue
    name=r['scene']
    tag=r['recipe']
    n=float(r['neo_s']);c=float(r['cycles_s']);g=n-c/10
    assert abs(c/n-float(r['speedup']))<1.e-8
    ts=ds=None
    if name in ('classroom','monster'):
        a,=[v for v in rows('production-timing.csv') if v['scene']==name and v['trial']==tag]
        ts,ds=float(a['trace_s']),float(a['denoise_s'])
        assert n==float(a['hot_s'])
    elif name in ('perfume_glass','phone_dark','speaker_light'):
        z=[v for v in rows('products.csv') if v['trial'].startswith(name+'-'+tag+'-')]
        assert len(z)==3 and all(v['ok']=='True' for v in z)
        ts,ds=[statistics.median(float(v[key]) for v in z)*.001 for key in ('trace','denoise')]
    elif name=='water':
        z=[json.loads(p.read_text())['row'] for p in (o/'stills').glob('water-'+tag+'-*/result.json')]
        assert len(z)==3
        ts,ds=[statistics.median(v[k] for v in z)*.001 for k in ('trace_ms','denoise_ms')]
    elif name=='volume':
        a=json.loads((o/'volume/native.json').read_text())
        ts,ds=[a[k]*.001 for k in ('trace_ms','denoise_ms')]
    qualified.append(dict(scene=name,recipe=tag,neo_s=n,cycles_s=c,speedup=c/n,budget_s=c/10,over_s=g,
                          trace_s=ts,trace_pct=100*ts/n if ts else None,denoise_s=ds,denoise_pct=100*ds/n if ds else None))
write('certified-costs.csv',sorted(qualified,key=lambda r:-r['over_s']))
h=o/'profile/classroom/cost_histogram.json'
if not h.exists():quit()
record=json.loads(h.read_text())
assert record['diagnostic_only'] and record['device']=='metal' and record['spp']==32 and record['seed']==42
old=json.loads((o.parent/'r10/profile/classroom/cost_histogram.json').read_text())
for k in ['seed','spp','width','height','path_limits','source_controls','controls','profile','denoiser','device']:
    assert record[k]==old[k],k
a=record['histogram'];b=old['histogram']
cy=rows('../r10/depth/counts.csv')
hop={int(t['hop']):int(t['cycles_hop']) for t in cy}
assert len(cy)>=12 and a['hop'][0]==hop[0]==b['hop'][0] and sum(a['hop'])==sum(a['depth'])
assert not any(a['roulette'][:2]) and sum(a['roulette'][2:])>0
chain=[]
for i,c in enumerate(a['hop']):
    if c+hop.get(i,0)+b['hop'][i]==0:continue
    chain.append(dict(hop=i,cycles_diagnostic_r10=hop.get(i,0),neo_r10=b['hop'][i],neo_r11=c,change=c-b['hop'][i],
                      active_pct=c/a['hop'][0]*100,terminal=a['terminal'][i],roulette=a['roulette'][i]))
write('bounce.csv',chain)
print('R10 Cycles | R10 | R11 | R11 per sample | RR | flagged | max counters',sum(hop.values()),sum(b['hop']),sum(a['hop']),sum(a['hop'])/a['hop'][0],sum(a['roulette']),sum(a['terminal']),a['maxima'])
