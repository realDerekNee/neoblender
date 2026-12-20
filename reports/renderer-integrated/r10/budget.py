"""Timing diagnostics only. Never fill the certification columns or aggregate incomplete rows."""
from pathlib import Path
import csv,json,statistics
root=Path(__file__).resolve().parent
def read(file):
    p=root/file
    return list(csv.DictReader(p.open())) if p.exists() else []
rows=[]
cuts=read('production-timing.csv')
for r in read('summary.csv'):
    name=r['scene']
    t=r['neo_s']
    c=r['cycles_s']
    trace=None
    denoise=None
    recipe=r['recipe']
    if name in ('classroom','monster'):
        times=[x for x in cuts if x['scene']==name]
        control=[x for x in times if x['trial']=='cycles_32']
        if not control: continue
        c=control[0]['hot_s']
        variants=[x for x in times if x['trial'].startswith('neo_')]
        if not variants: continue
        fastest=min(variants,key=lambda item:float(item['hot_s']))
        t,recipe=fastest['hot_s'],fastest['trial']
        trace,denoise=fastest['trace_s'],fastest['denoise_s']
    elif name=='volume':
        p=root/'volume/native.json'
        if p.exists():
            d=json.loads(p.read_text()); trace=d['trace_ms']/1000; denoise=d['denoise_ms']/1000
    elif name!='film':
        variants=[x for x in read('recipes.csv') if int(x['n'])==3 and x['scene']==name]
        if not variants: continue
        fastest=min(variants,key=lambda item:float(item['ms']))
        recipe=fastest['recipe']
        t=float(fastest['ms'])/1000
        data=[x for x in read('products.csv') if x['trial'].startswith(name+'-'+recipe+'-')]
        if len(data)==3:
            trace,denoise=[statistics.median(float(x[k]) for x in data)/1000 for k in ('trace','denoise')]
        if name=='water':
            data=[json.loads(p.read_text())['row'] for p in (root/'stills').glob('water-cascade-*/result.json')]
            if len(data)==3:
                trace,denoise=[statistics.median(float(x[k]) for x in data)/1000 for k in ('trace_ms','denoise_ms')]
    if not t or not c: continue
    rows.append(dict(scene=name,recipe=recipe,neo_s=float(t),cycles_s=float(c),budget_s=float(c)/10,over_s=float(t)-float(c)/10,trace_s=trace,denoise_s=denoise,qualified=r['qualified']=='True' and recipe==r['recipe']))
if rows:
    with (root/'fastest-measured.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(sorted(rows,key=lambda r:-r['over_s']))
