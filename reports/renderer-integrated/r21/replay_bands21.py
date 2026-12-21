"""CPU reconstruction of actual band boundaries, without assigning elapsed time to unfinished work."""
from pathlib import Path
import math,json,csv
from collections import Counter
r=Path(__file__).resolve().parent
folder=r/'evidence/scanObserve'
def get(p):return json.loads((folder/p).read_bytes())
def output(path,rows):
    with (r/path).open('w') as f:
        c=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        c.writeheader();c.writerows(rows)
t=get('post1/result.json')['result']['trace']
w,h,lanes,cap,pilot=t['width'],t['height'],t['sample_group'],t['wave_capacity_paths'],t['adaptive']['pilot']
assert (w,h,lanes,pilot)==(2538,1080,2,4)
assert t['wave_target_ms']==36 and t['wave_prior_limit_ms']==45 and cap==522828 and t['wave_capacity_rows']==h
assert all(f['packed_slots']==0 for f in t['adaptive']['frames'])
rows=[];summary=[]
for idx,seed in enumerate((17431,7927),1):
    file=folder/f'post{idx}/run.log'
    layer_id,=[line.split()[1] for line in file.read_text().splitlines() if line.startswith('LIVE_LAYER ')]
    begun=None
    count=0
    def events():
        global begun
        for line in file.read_text().splitlines():
            if not line.startswith('R21_'):continue
            kind,fr,group,phase,y,n,pid,*span=line.split()
            assert pid==layer_id and phase=='0'
            key=tuple(map(int,(fr,group,y,n)))
            if kind=='R21_BEGIN':
                assert begun is None and not span
                begun=key
            else:
                assert kind=='R21_END' and begun==key
                begun=None
                yield (*key,float(span[0]))
        if begun:yield (*begun,None)
    frame=-1
    for f,g,start,n,ms in events():
        if f!=frame:
            assert f==frame+1 and g==0 and not start
            frame=f
            costs=[0.]*h
            current=65536//(lanes*w)
            band=-1
            y=h
        if g!=band:
            assert g==band+1 and y==h and start==0
            y=0
            band=g
        assert start==y and 0<n<=h-y
        wanted=min(h-start,current)
        limit=wanted
        sparse=g*lanes>=pilot
        if sparse:
            val=0
            for j in range(wanted):
                val+=costs[y+j]
                if val>45:
                    limit=max(1,j)
                    break
        if not sparse:
            expected=min(limit,cap//(w*lanes))
        elif idx==1:
            active=t['wave_active_widths'][24*f+g]
            pixels=0
            expected=0
            for j in range(limit):
                pixels+=active[(y+j)//8]
                if pixels*lanes>cap:break
                expected+=1
        else:
            expected=limit if limit*w*lanes<=cap else None
            assert n*lanes*w<=cap or expected is None
        if expected is not None:assert expected==n,(seed,f,g,start,n,expected,wanted,limit)
        if idx==1:
            assert n==t['wave_rows'][count] and abs(t['submission_ms'][count]-ms)<.00001
        prev=sum(costs[y:y+n]) if sparse else None
        rows.append(dict(seed=seed,frame=f,group=g,stage=0,pid=layer_id,start=y,count=n,wanted=wanted,by_cost=limit,
          previous_row_cost_ms=round(prev,6) if prev is not None else '',known_size=expected is not None,ms=ms,completed=ms is not None))
        if ms is not None:
            if ms>45 or (ms<27 and n==current):current=max(1,min(int(n*36/ms),current*2,h))
            costs[y:y+n]=[ms/n]*n
        count+=1;y+=n
    for f in range(frame+1):
        a=[v for v in rows if v['seed']==seed and v['frame']==f]
        timed=[v['ms'] for v in a if v['completed']]
        summary.append(dict(seed=seed,frame=f,pid=layer_id,submitted=len(a),ended=len(timed),valid_rows=sum(v['known_size'] for v in a),groups=a[-1]['group']+1,
             over45=sum(z>45 for z in timed),over60=sum(z>60 for z in timed),max_completed_ms=max(timed),prior_reduced=sum(v['by_cost']<v['wanted'] for v in a)))
    assert (begun is None if idx==1 else begun==(1,3,214,28))
assert len([v for v in rows if not v['completed']])==1
output('commands.csv',rows)
output('dispatch.csv',summary)
sub=[v for v in rows if v['seed']==7927 and v['group']==3 and v['start']<=241 and v['start']+v['count']>214]
output('scan-rows.csv',sub)
print(len(rows),summary[-1],sub[-1])
