"""Report all pre-registered thresholds, including failed seeds. Do not select a new default."""
from pathlib import Path
from statistics import median
from collections import defaultdict
import json,csv
r=Path(__file__).resolve().parent
groups=defaultdict(list)
for row in csv.DictReader((r/'products-cost.csv').open()):
    if row['label'].endswith('Sweep'):groups[row['label'],row['tag']].append(row)
out=[]
for (label,tag),arr in groups.items():
    assert len(arr)==3 and {a['seed'] for a in arr}=={'365','2027','7919'}
    assert len({z['owner'] for z in arr+groups[label,'aux']})==1
    assert len({z['cy_ms'] for z in arr+groups[label,'candidate']})==1
    p=arr[0]
    if tag=='aux':assert p['tree'].startswith('22bb78e2')
    else:assert p['tree'].startswith('a41ffdea')
    S=lambda field:[float(z[field]) for z in arr]
    high=lambda k:max(map(abs,S(k)))
    row=dict(label=label,ticket=p['owner'],tag=tag,actual=median(S('actual')),total=median(S('total_ms')),
             trace=median(S('trace_ms')),denoise=median(S('denoise_ms')),cy=median(S('cy_ms')),worst_noise=high('noise'),
             cy_noise=high('cy_noise'),abs_bias=high('bias'),channel=high('worst'),
             seeds=sum(x['pass_linear']=='True' for x in arr))
    out.append(row)
    print(label,tag,*[round(v,3) for v in list(row.values())[3:]])
if out:
    with (r/'sweep.csv').open('w') as fp:
        t=csv.DictWriter(fp,fieldnames=list(out[0]),lineterminator='\n')
        t.writeheader();t.writerows(out)
