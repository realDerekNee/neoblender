"""Show within-process and between-process variation without selecting the fastest runs."""
from collections import defaultdict
from tables import *
def variation():
    with (R/'frames.csv').open() as f:fs=list(csv.DictReader(f))
    repeat=defaultdict(list)
    for x in fs:
        if x['arm']=='Cycles':continue
        key=tuple(x[k] for k in ('ticket','batch','code','arm','seed','binary_sha','flags'))
        repeat[key].append(x)
    rows=[]
    for key,vs in repeat.items():
        assert len(vs)>=2
        ticket,batch,code,arm,seed,sha,_=key
        row=dict(ticket=ticket,batch=batch,code=code,arm=arm,seed=seed,binary_sha=sha,
            runs='/'.join(x['run'] for x in vs),n=len(vs),unique_active=len(set(x['active'] for x in vs)),
            unique_linear=len(set(x['linear_sha'] for x in vs)))
        for item in ['wall_ms','trace_ms','denoise_ms','noise_pct']:
            values=[float(x[item]) for x in vs]
            row.update({item+'_'+k:v for k,v in zip(['min','max','max_over_min_pct','range'],(min(values),max(values),delta(min(values),max(values)) if min(values)>0 else '',max(values)-min(values)))})
        rows.append(row)
    save('repeat',rows)
    for k,g in itertools.groupby(rows,key=lambda r:r['ticket']):
        group=list(g)
        print(group[0]['batch'],group[0]['code'],'max same seed variation',*[round(max(x[item+'_max_over_min_pct'] for x in group),2) for item in ['wall_ms','trace_ms','denoise_ms']], 'max noise span pp',max(x['noise_pct_range'] for x in group))
if __name__=='__main__':variation()
