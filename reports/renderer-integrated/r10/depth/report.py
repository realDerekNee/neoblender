"""Compare observed main-path intersections; never feed these diagnostic timings to the score."""
import csv,json,sys,statistics
from pathlib import Path
q=Path(__file__).resolve().parent
o=q.parent
sys.path.insert(0,'bench/integrated')
from scene_profile import require_saved,from_file,settings
def get(p):return json.loads(p.read_text())
scene='classroom'
saved=from_file(o,scene)
limits=settings(saved)[1]
h=q/'cycles.json'
f=o/'profile/classroom/cost_histogram.json'
rows=[]
d={}
for k,file in [('cycles',h),('neo',f)]:
    if not file.is_file():continue
    r=get(file)
    require_saved(saved,r)
    assert r['diagnostic_only'] and r['seed']==42 and r['spp']==32
    a=r['histogram']
    for x in ('hop','depth','terminal'):
        assert len(a[x])==32 and all(type(n)==int and n>=0 for n in a[x])
    assert sum(a['hop'])==sum(a['depth']) and a['hop'][0]==1920*1080*32 and not a['hop'][-1]
    if k=='cycles':
        assert len(a['kernel'])==8 and a['kernel'][:6]==[i+1 for i in limits[:5]]+limits[5:],a['kernel']
    else:
        assert len(a['maxima'])==6 and all(0<=i<=j for i,j in zip(a['maxima'],[n+1 for n in limits[:4]]+limits[4:]))
    d[k]=a
assert d
avgs={k:sum(a['hop'])/a['hop'][0] for k,a in d.items()}
for i in range(32):
    if not any(a['hop'][i] for a in d.values()):break
    row={'hop':i}
    for k in ('cycles','neo'):
        a=d.get(k,{})
        for t in ('hop','depth','terminal','roulette'):
            row[k+'_'+t]=(a[t][i] if t in a else None)
        row[k+'_pct']=100*a['hop'][i]/a['hop'][0] if a else None
    rows.append(row)
with (q/'counts.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
(q/'stats.json').write_text(json.dumps(dict(queries_per_sample=avgs,queries={k:sum(a['hop']) for k,a in d.items()},saved=limits,kernel=d.get('cycles',{}).get('kernel'),maxima=d.get('neo',{}).get('maxima')),indent=2)+'\n')
print((q/'stats.json').read_text())
