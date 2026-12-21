"""Publish measured comparisons only. Do not impute unchanged files as passing a scene."""
import json,csv
from pathlib import Path
r=Path(__file__).resolve().parent
def tab(f):return list(csv.DictReader((r/f).open()))
cost=tab('product-stages.csv')
rows=[]
items='phone perfume speaker classroom monster volume water animation spring junk lone-monk barcelona-pavilion racing-car scanlands'.split()
for x in tab('chain.csv'):
    n=x['stage'];base=x['parent']
    if x['files']=='0':continue
    row={k:x[k] for k in ('track','commit','parent','stage','code_id')}
    row.update({k:'unmeasured' for k in items})
    for key in ('phone','speaker'):
        ticket=key+{'sp':'Pair','sc':'Scenes','hard':'Studio'}[x['track']]
        def find(k):return [y for y in cost if y['stage']==k and y['scene']==key and y['label']==ticket]
        if not find(n) or not find(base):continue
        a,=find(base);b,=find(n)
        assert a['owner']==b['owner'] and a['cycles']==b['cycles']
        row[key]=f"ticket {a['owner']} | {float(b['total'])-float(a['total']):+.3f} ms | gates {b['passing']}/3"
    for key in ('monster','classroom'):
        if not (r/'real-pairs.csv').exists():continue
        a=[q for q in tab('real-pairs.csv') if q['parent']==base and q['stage']==n and q['scene']==key]
        if not a:continue
        assert len(a)==1
        row[key]=f"ticket {a[0]['ticket']} | {float(a[0]['delta_ms']):+.3f} ms | gates {a[0]['passed']}/2"
    row['internal_direct']=sum(row[k]!='unmeasured' for k in items[:10])
    row['enabled']='no'
    rows.append(row)
with (r/'regression.csv').open('w') as f:
    wr=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
    wr.writeheader();wr.writerows(rows)
print(len(rows),'isolated changes,',sum(q['internal_direct'] for q in rows),'same-ticket internal cells')
