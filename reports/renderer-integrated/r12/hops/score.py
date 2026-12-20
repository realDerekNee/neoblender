"""Derive diagnostic stage times without scaling them to delivery samples. Keep signed noisy differences."""
from pathlib import Path
import json,csv,math,statistics as stats
d=Path(__file__).resolve().parent
def read(f):return json.loads((d/f).read_text())
def write(f,rows):
    with (d/f).open('w') as fp:
        w=csv.DictWriter(fp,fieldnames=dict.fromkeys(k for r in rows for k in r),lineterminator='\n')
        w.writeheader();w.writerows(rows)
raw=[]
def add(name,i,spp,arr,paths=None):
    assert len(arr)==4 and all(math.isfinite(x) for x in arr)
    raw.append(dict(scene=name,sweep=run,hop=i,spp=spp,paths=paths,hit_ms=arr[0],shade_ms=arr[1],shadow_ms=arr[2],queue_ms=arr[3],total_ms=sum(arr)))
if (d/'monster-raw.json').exists():
    z=read('monster-raw.json')
    counts=read('monster-count.json')['paths']
    last=max(i for i,t in enumerate(counts) if t)
    records=z['records'];assert records[0][0]==records[-1][0]==999
    pos=1
    for run,order in enumerate(z['orders']):
        group=records[pos:pos+len(order)]
        assert [q[0] for q in group]==order and sorted(order)==list(range(3*(last+1)+1))
        t={q[0]:q[1] for q in group}
        add('Monster',-1,z['spp'],[0,0,0,t[0]])
        for i in range(last+1):
            a,b,c,e=[t[3*i+k] for k in range(4)]
            add('Monster',i,z['spp'],[b-a,c-b,e-c,0],counts[i])
        pos+=len(order)
        assert abs(sum(v['total_ms'] for v in raw if v['scene']=='Monster' and v['sweep']==run)-t[max(t)])<1e-4
    assert pos==len(records)-1
if (d/'perfume-raw.json').exists():
    z=read('perfume-raw.json')
    for run,hops in enumerate(z['records'][1:]):
        for i,(queue,intersect,shade,shadow,exact) in enumerate(hops):
            if sum(hops[i])>0:add('Perfume',i,z['row']['spp'],[intersect+exact,shade,shadow,queue])
def summarize(scene,hop,rows):
    vals=dict(scene=scene,hop=hop,spp=rows[0]['spp'],paths=rows[0]['paths'] if isinstance(hop,int) else None)
    for k in ('hit','shade','shadow','queue','total'):
        x=[sum(t[k+'_ms'] for t in rows if t['sweep']==r) for r in sorted({t['sweep'] for t in rows})]
        vals.update(n=len(x),**{k+'_ms':stats.median(x),k+'_lo':min(x),k+'_hi':max(x),k+'_mad':stats.median(abs(y-stats.median(x)) for y in x)})
    return vals
agg=[];hops=[]
for s in ('Monster','Perfume'):
    subset=[x for x in raw if x['scene']==s]
    if not subset:continue
    for i in sorted({x['hop'] for x in subset}):
        hops.append(summarize(s,i,[x for x in subset if x['hop']==i]))
    for k,rs in [('full',subset),('camera',[x for x in subset if x['hop']==0]),('indirect',[x for x in subset if x['hop']>=1]),('tail',[x for x in subset if x['hop']>=4])]:
        if rs:agg.append(summarize(s,k,rs))
if raw:
    write('samples.csv',raw);write('hops.csv',hops);write('totals.csv',agg)
    for r in agg:print(r['scene'],r['hop'],*(round(r[k+'_ms'],4) for k in ['hit','shade','shadow','queue','total']))
