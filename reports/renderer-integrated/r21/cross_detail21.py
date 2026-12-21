"""Re-read the original unscaled evidence. Historical rows are diagnostics only."""
from panels21 import r,load,sha,gradient,metric,table
import sys,hashlib,subprocess as sp,csv,statistics as st
from pathlib import Path
from PIL import Image
import numpy as np
d=Path('.integrate/rr21/bridges/sc535ac6/bench/integrated').resolve()
assert (d/'detail_gate.py').read_bytes()==sp.check_output(['git','show','535ac6ec:bench/integrated/detail_gate.py'])
sys.path.insert(0,str(d))
from detail_gate import sharpness
def read(f):return list(csv.DictReader(f.open()))
cases=[];summary=[]
def inspect(n,key,mode,ticket,seed,name,ref,cy,neo,error):
    a=gradient(ref,cy,neo)
    b=sharpness(neo,cy,ref)
    assert (a['grad_energy'],a['grad_dot_c'],a['grad_dot_n'],a['grad_ok'])==(b['reference_dot'],b['cycles_dot'],b['neo_dot'],b['sharpness_pass'])
    cases.append(dict(round=n,variant=key,method=mode,ticket=ticket,seed=seed,name=name,error_pass=error,
                  **a,grad_and_error=bool(error and a['grad_ok'])))
def finish(n,key):
    rows=[z for z in cases if z['round']==n and z['variant']==key]
    assert len({z['ticket'] for z in rows})==1
    summary.append(dict(round=n,variant=key,ticket=rows[0]['ticket'],count=len(rows),error=sum(q['error_pass'] for q in rows),
        gradient=sum(q['grad_ok'] for q in rows),joint=sum(q['grad_and_error'] for q in rows),
        neo_median=round(100*st.median(q['grad_n'] for q in rows),3),cycles_median=round(100*st.median(q['grad_c'] for q in rows),3),
        cycles90=sum(10*q['grad_dot_c']>=9*q['grad_energy'] for q in rows),method=rows[0]['method']))
for n in [21,20]:
    source=r.parent/f'r{n}'
    for f in sorted(source.glob('detail-*.csv')):
        key=f.stem[7:]
        z=load(f.with_suffix('.json'))
        assert z['complete'] and sha(f)==z['data'] and sha(f.with_suffix('.png'))==z['png']
        im=Image.open(f.with_suffix('.png')).convert('RGB')
        for row in read(f):
            yy,ww,hh=map(int,(row['top'],row['w'],row['h']))
            ref,cy,neo=[np.asarray(im.crop((xx,yy,xx+ww,yy+hh))) for xx in (18,320,622)]
            info=metric(ref,cy,neo,row['gate'])
            for col in ('abs_c','abs_n','sq_c','sq_n'):
                assert int(row[col])==info[col]
            assert row['owner']==str(z['owner']) and row['tree']==z['tree']
            inspect(n,key,'linear-mean-then-display',row['owner'],row['seed'],row['name'],ref,cy,neo,info['error_ok'])
        finish(n,key)
# Legacy four-column panels store two separate display references. Double both
# inputs so the original fixed-point average is exact. Never use these to score R21.
old=r.parent/'r19'
for z in read(old/'detail-results.csv'):
    if z['rc']!='0' or z['count']!='8' or z['role']!='main':continue
    file=old/z['panel']
    assert sha(file)==z['panel_sha']
    im=Image.open(file).convert('RGB')
    n=int(z['round']);key=z['variant']
    boxes=[q for q in read(old/'detail-boxes.csv') if q['variant']==key and q['round']==str(n)]
    assert len(boxes)==8
    for j,q in enumerate(boxes):
        y=132+j*184
        assert z['ticket']==q['ticket'] and q['w']=='288' and q['h']=='144'
        a,b,c,d1=[np.asarray(im.crop((x,y,x+288,y+144)),dtype=np.int32) for x in (18,314,610,906)]
        x,y1=[int(np.abs(v*2-a-b).sum()) for v in (c,d1)]
        assert (x,y1)==(int(q['cy_sum2']),int(q['neo_sum2']))
        inspect(n,key,'legacy-display-mean-only',q['ticket'],q['seed'],q['box'],a+b,2*c,2*d1,y1<=x)
    finish(n,key)
table(r/'cross-detail.csv',cases)
table(r/'cross-summary.csv',summary)
print('matches',len(cases),'windows,',len(summary),'separate tickets')
