"""Separate a global exposure shift from regional linear-light residuals, at the fixed 30 fps."""
import csv,json,math
from pathlib import Path
from statistics import mean
r=Path(__file__).resolve().parent
def read(f):return json.loads(f.read_text())
def write(name,rows):
    with (r/name).open('w') as f:
        t=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        t.writeheader()
        t.writerows(rows)
frames=[]
for lease in read(r/'shot-register.json')[1:]:
    if lease['rc']:break
    d=r/'evidence'/lease['label']
    assert read(d/'manifest.json')['rc']==0
    part=read(d/'part.json')
    assert part['first']==len(frames) and part['owner']==lease['owner']
    frames.extend(part['rows'])
assert frames and len(frames)==read(r/'temporal.json')['paired']
zones=['NW','N','NE','W','C','E','SW','S','SE']
detail=[]
for i,x in enumerate(frames):
    assert x['frame']==i
    target=x['target_tiles']
    assert len(target)==9 and all(len(t)==3 for t in target)
    norm=sum(sum(t) for t in target)
    assert norm>0
    for k in ('neo','cy'):
        f=x[k]
        t=f['tiles']
        pieces=[100*(sum(a)-sum(b))/norm for a,b in zip(t,target,strict=True)]
        # Sum of signed contributions equals the original whole-frame linear bias.
        assert abs(sum(pieces)-f['linear']['bias_pct'])<0.002
        row=dict(frame=i,renderer=k,bias=f['linear']['bias_pct'],noise=f['linear']['noise_pct'],
                 worst=f['linear']['worst_pct'],adjacent_mse=f['display']['adjacent_mse'],linear_ok=x['linear_ok'])
        detail.append(dict(row,**dict(zip(zones,pieces))))
write('region-frames.csv',detail)
windows=[(i,min(i+30,len(frames))) for i in range(0,min(180,len(frames)),30)]
if len(frames)==181:windows[-1]=(150,181)
if len(frames)>30:windows.append((30,min(80,len(frames))))
out=[]
for begin,end in windows:
    for k in ('neo','cy'):
        subset=[row for row in detail if row['renderer']==k and begin<=row['frame']<end]
        assert len(subset)==end-begin
        rms=[x['adjacent_mse'] for x in subset if x['adjacent_mse'] is not None]
        summary=dict(start=begin,last=end-1,renderer=k,frames=len(subset),pairs=len(rms),temporal_rms=math.sqrt(mean(rms)) if rms else None,
                     worst_abs=max(abs(x['bias']) for x in subset),linear_pass=sum(x['linear_ok'] for x in subset))
        summary.update({col:mean(x[col] for x in subset) for col in ['noise','bias',*zones]})
        summary['largest']=max(zones,key=lambda col:abs(summary[col]))
        out.append(summary)
write('region-summary.csv',out)
for t in out:
    print(t['start'],t['last'],t['renderer'],*[round(t[x] or 0,3) for x in ('bias','worst_abs','noise','temporal_rms')],t['largest'],round(t[t['largest']],3))
