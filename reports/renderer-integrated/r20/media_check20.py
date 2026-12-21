"""Keep two protocols in distinct rows. Never select a fast still to replace the primary measure."""
import json,hashlib,statistics,csv,sys,math
from pathlib import Path
r=Path(__file__).resolve().parent
def read(f):return json.loads(f.read_bytes())
def valid(z):return abs(z['bias_pct'])<=2 and z['worst_pct']<=3 and math.isfinite(z['noise_pct'])
main=read(r/'builds/candidate.json')['tree']
rows=[]
for label in ['volumeC','volumeOnce']:
    d=r/'evidence'/label
    proof=read(d/'manifest.json')
    assert proof['rc']==0
    owner=proof['owner']
    base=d/'volume'
    one=label=='volumeOnce'
    data=read(base/'cycles/rows.json')
    check=read(base/'ref-proof.json')
    assert len(data)==(1 if one else 4)
    assert len(set(x['linear'] for x in data))==len(data)
    for i,x in enumerate(data):
        assert x['seed']==17431+7919*i and x['ms']>0 and x['transport']==check['transport'] and x['device']==check['device']
    if not one:original=check
    else:
        assert all(original[k]==check[k] for k in ['ir','source','ref','files','transport','device'])
        assert x['spp']==1024 and x['renders']==1 and not x['adaptive'] and not x['denoise']
        assert x['script']==hashlib.sha256((r/'cy_once20.py').read_bytes()).hexdigest()
    for tag in (['candidate'] if one else ['base','cap','candidate']):
        a=read(base/tag/'quality.json')
        assert a['clean'] and a['owner']==owner and a['head']==main and a['seed']==42
        z=read(base/tag/'neo-42/result.json')
        assert z['owner']==owner and z['head']==main
        assert a['cap']==z['row']['spp']==z['hot']['cap']
        assert a['ms']==max(z['hot']['ms']) and a['cy_ms']==sum(y['ms'] for y in data) and a['reference']==check['ref']
        c=a['cycles'];n=a['neo']
        meets=valid(c) and valid(n) and n['noise_pct']<=c['noise_pct']
        rows.append(dict(label=label,owner=owner,tag=tag,tree=main,reference=a['reference'],cap=a['cap'],target=a['adaptive'],seed=a['seed'],cy_ms=a['cy_ms'],ms=a['ms'],trace=z['row']['trace_ms'],filter=z['row']['denoise_ms'],cy_noise=c['noise_pct'],cy_bias=c['bias_pct'],cy_rgb=c['worst_pct'],noise=n['noise_pct'],bias=n['bias_pct'],rgb=n['worst_pct'],gate=meets))
        print(label,tag,round(a['cy_ms'],1),round(a['ms'],1),round(c['noise_pct'],4),round(n['noise_pct'],4),round(c['bias_pct'],4),meets)
with (r/'volume.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
