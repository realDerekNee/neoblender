"""Compare the same fixture and seeds before and after the port, independent of the ten project decisions."""
from pathlib import Path
import json,hashlib,csv,sys
import numpy as np
sys.path.insert(0,'.integrate/rr15')
import delivery13 as a,lane13 as l,proof13 as p
r=Path(__file__).resolve().parent
a.verify()
lease=l.read(r/'lease-candidate.json')
q=(r/'queue.log').read_text().splitlines()
assert [line.split()[1:3] for line in q]==[[v,'candidate'] for v in ('REQUEST','TAKE','END','RETURN')]
assert q[-1].endswith(' 0') and all(s.split()[-1]==lease['owner'] for s in q[1:3])
assert 0<int(q[2].split()[0])-int(q[1].split()[0])<lease['limit']<=570
assert lease['exclusive'] and lease['head']==a.f.FROZEN
rows=[]
for route in ['cpu','wave','fused']:
    variants={}
    for which in ['before','after']:
        directory=r/(which+'-'+route)
        request,log=p.verify_job(directory,lease)
        proof=l.read(directory/'receipt.json')
        assert proof['owner']==lease['owner'] and proof['head']==a.f.FROZEN
        assert proof['program']==request['program'] and proof['route']==route
        arrays={}
        for file,sha in proof['files'].items():
            raw=directory/file
            assert l.digest(raw)==sha
            cap,mirror,alpha=map(float,raw.stem.split('-'))
            data=np.fromfile(raw,dtype='<f4').reshape((24,24,3))
            assert np.isfinite(data).all()
            arrays[(cap,mirror,alpha)]=(data,sha)
        variants[which]=arrays
    assert len(variants['before'])==len(variants['after'])==12
    for t,(left,b) in sorted(variants['before'].items()):
        cap,mirror,alpha=t
        right,c=variants['after'][t]
        expected=min(3*alpha,1.) if cap else 3*alpha
        x,y=(float(s[6:18,6:18].mean(dtype='float64')) for s in (left,right))
        rows.append(dict(route=route,cap=cap,mirror=int(mirror),coverage=alpha,expected=expected,before=x,after=y,
                         error_before=abs(x-expected),error_after=abs(y-expected),unchanged=b==c,negative_control=(not cap or alpha==1.),before_sha=b,after_sha=c))
with (r/'sheet.csv').open('w') as fp:
    w=csv.DictWriter(fp,fieldnames=rows[0],lineterminator='\n')
    w.writeheader();w.writerows(rows)
for route in ['cpu','wave','fused']:
    rr=[row for row in rows if row['route']==route]
    print(route,'max error',max(x['error_before'] for x in rr),max(x['error_after'] for x in rr),'negative controls changed',sum(not x['unchanged'] for x in rr if x['negative_control']))
