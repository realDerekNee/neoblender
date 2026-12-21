"""Decompose warm times per valid seed. Historical rows are never used in a new speedup."""
from pathlib import Path
from statistics import median
import csv,json,hashlib
r=Path(__file__).resolve().parent
def load(p):return json.loads(p.read_text())
out=[]
for version in (18,19):
    directory=r.parent/('r'+str(version))
    for key,case in [('junk','junkC'),('lone-monk','loneC'),('barcelona-pavilion','barcaC'),('racing-car','raceC'),('classroom','classC'),('monster','monsterC'),('spring','springC' if version==18 else 'springOrder')]:
        d=directory/'evidence'/case
        if not (d/'manifest.json').exists() or load(d/'manifest.json')['rc']:continue
        for f in sorted(d.glob('quality-*.json')):
            a=load(f)
            if a['stage']!='candidate':continue
            c=load(d/('post'+str(a['order']))/'result.json')['result']
            layers=c.get('layer_traces') or {'main':c['trace']}
            assert all(len(t['trace_ms'])==3 and len(t['denoise_ms'])==3 for t in layers.values())
            for name,t in layers.items():
                trace=median(t['trace_ms'][1:]);den=median(t['denoise_ms'][1:])
                assert all(0<z for z in t['submission_ms'])
                rest=(a['warm']-trace-den) if len(layers)==1 else ''
                out.append(dict(version=version,key=key,stage=a['tree'],owner=a['owner'],seed=a['seed'],layer=name,
                    samples=t['spp'],hot_ms=a['warm'],trace=trace,denoise=den,rest=rest,stages=t['stages'],
                    max_bands=t['wave_bands'],submits_sum_3frames=len(t['submission_ms']),guides=t.get('denoise_guides'),
                    noisy_guides=t.get('noisy_guides'),peak_ms=max(t['submission_ms']),clock_identity=a['reference']))
with (r/'components.csv').open('w') as fp:
    c=csv.DictWriter(fp,fieldnames=out[0].keys(),lineterminator='\n')
    c.writeheader();c.writerows(out)
for k in dict.fromkeys(i['key'] for i in out):
    for v in (18,19):
        subset=[a for a in out if a['key']==k and a['version']==v and a['rest']!='']
        if subset:print(k,v,*[round(median(a[f] for a in subset),1) for f in ['hot_ms','trace','denoise','rest','peak_ms']])
