"""Assess paired candidates only where the immediate predecessor is on the same clean lease."""
from verify17 import *
from collections import defaultdict
root=Path(__file__).resolve().parent
items,tickets,trees=recheck()
sets=defaultdict(dict)
for d in items:
    k=(d['label'],d['scene'],d['engine'],d['tag'])
    sets[k][d['seed']]=d
def stats_of(x):
    series=list(x.values())
    warm=[a['ms'] for a in series]
    skip=int(series[0]['engine']!='gpu_bench')
    spread=max(max(a['times'][skip:])-min(a['times'][skip:]) for a in series)
    out={'ms':stats.median(warm),'range':spread}
    for k in ('noise_pct','bias_pct','worst_pct'):
        v=[abs(a['neo'][k]) for a in series]
        out[k]=max(v)-min(v)
    return out
def compare(label,scene,engine,before,after):
    a=sets[label,scene,engine,before]
    b=sets[label,scene,engine,after]
    need(set(a)==set(b),'different seeds')
    for seed in a:
        for k in ('owner','source','control','ref','cy_ms','controls','seed','cap'):
            need(a[seed][k]==b[seed][k],k)
    sa,sb=stats_of(a),stats_of(b)
    delta=sb['ms']-sa['ms']
    tolerance=max(sa['range'],sb['range'])
    x=dict(label=label,scene=scene,engine=engine,before=before,after=after,owner=next(iter(a.values()))['owner'],
           t0=sa['ms'],t1=sb['ms'],delta_ms=delta,delta_pct=100*delta/sa['ms'],repeat_ms=tolerance,slower=bool(delta>tolerance))
    loss=False
    for key in ('noise_pct','bias_pct','worst_pct'):
        change=max(abs(b[seed]['neo'][key])-abs(a[seed]['neo'][key]) for seed in a)
        spread=max(sa[key],sb[key])
        x[key+'_change']=change
        x[key+'_variation']=spread
        loss|=change>spread
    x['numeric']=all(a['numeric'] for a in b.values())
    x['loss']=loss
    x['status']='incomplete' if scene=='perfume_glass' or not x['numeric'] else 'quality' if loss else 'time' if x['slower'] else 'no_observed_loss'
    return x
ordered=rows('series.csv')
pairs=[];census=[]
for z in ordered:
    a,b=z['parent'],z['stage']
    tests=[]
    for label,scene,engine,tag in list(sets):
        if tag!=b or (label,scene,engine,a) not in sets:continue
        tests.append(compare(label,scene,engine,a,b))
    census.append(dict(stage=b,commit=z['commit'],parent=a,paired=len(tests),slower=sum(t['slower'] for t in tests),
                       loss=sum(t['loss'] for t in tests),numeric_fail=sum(not t['numeric'] for t in tests),
                       scope='same-lease pairs only',decision='isolated'))
    pairs+=tests
def put(name,data):
    with (root/name).open('w') as f:
        z=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n')
        z.writeheader()
        z.writerows(data)
put('deltas.csv',pairs)
put('admission.csv',census)
full=[]
for label,scene,engine,tag in list(sets):
    if tag=='aux' and (label,scene,engine,'base') in sets:full.append(compare(label,scene,engine,'base','aux'))
put('endpoints.csv',full)
print('adjacent',len(pairs),'endpoints',len(full))
