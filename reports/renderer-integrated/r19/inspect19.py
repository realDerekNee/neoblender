"""Compare alternate filters measured on the last linear raw frame. No wall clock results here."""
from pathlib import Path
import json,hashlib,csv,statistics,math
r=Path(__file__).resolve().parent
def get(path):return json.loads(path.read_text())
rows=[]
for label,main in [('classLight','classC'),('monsterLight','monsterC')]:
    d=r/'evidence'/label
    if not (d/'manifest.json').exists():continue
    man=get(d/'manifest.json')
    if man['rc']:continue
    for num,seed in enumerate((17431,7927),1):
        a=get(d/f'planes-{num}.json')
        b=get(r/'evidence'/main/f'quality-{num}.json')
        assert a['seed']==b['seed']==seed and man['owner']==a['owner'] and b['reference']==a['ref']['target']
        for v in ('probe','checked'):
            samples=[z for z in a['rows'] if z['variant']==v]
            assert len(samples)==6 and len(set(t['plane'] for t in samples))==6
            for rec in samples:
                assert rec['tree']==get(r/'builds'/(v+'.json'))['tree']
                assert rec['program']==get(r/'builds'/(v+'.json'))['sha256']['instanced']
                assert math.isfinite(rec['noise']) and rec['noise']>=0
                if rec['plane']=='sent':assert rec['delta']<0.0001
                x=dict(scene=a['scene'],owner=a['owner'],seed=seed,reference=b['reference'],cy_noise=a['cy']['noise_pct'],**rec)
                rows.append(x)
        print(a['scene'],seed,'|',[(x['variant'],x['plane'],round(x['noise'],3),round(x['bias'],3),x['mass']) for x in rows[-12:] if x['plane'] in ('prior','sent')])
if rows:
    with (r/'filters.csv').open('w') as fp:
        c=csv.DictWriter(fp,fieldnames=rows[0].keys(),lineterminator='\n')
        c.writeheader();c.writerows(rows)
