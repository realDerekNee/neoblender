"""Summarize contiguous, pre-defined one-second windows and the terminal frame."""
from pathlib import Path
from statistics import mean
import csv,json,math,shutil
r=Path(__file__).resolve().parent
assert __debug__ and shutil.disk_usage(r).free>4*2**30
source=json.loads((r/'temporal.json').read_text())
data=list(csv.DictReader((r/'frames.csv').open()))
parts={who:[z for z in data if z['renderer']==who] for who in ('neo','cy')}
assert all([int(z['frame']) for z in a]==list(range(source['paired'])) for a in parts.values())
for a,b in zip(*parts.values()):
    assert a['owner']==b['owner'] and a['linear_ok']==b['linear_ok']
def window(k,lo,hi):
    rows=parts[k][lo:hi]
    def avg(m):return mean(float(t[m]) for t in rows if t[m])
    return dict(**{m:avg(m) for m in ['bias_pct','noise_pct','psnr_db','center_mae']},
        motion=avg('change_mae') if any(t['change_mae'] for t in rows) else None,
        adjacent=math.sqrt(avg('adjacent_mse')) if any(t['adjacent_mse'] for t in rows) else None,
        worst_abs_bias=max(abs(float(z['bias_pct'])) for z in rows),
        worst_rgb=max(float(z['worst_pct']) for z in rows))
zones=[]
for i in range(0,source['paired'],30):
    stop=min(i+30,source['paired'])
    if i==180:break
    if stop==180 and source['complete']:stop=181
    for who in parts:
        zones.append(dict(start=i,end=stop-1,renderer=who,frames=stop-i,**window(who,i,stop)))
with (r/'video-seconds.csv').open('w') as f:
    out=csv.DictWriter(f,fieldnames=list(zones[0]),lineterminator='\n')
    out.writeheader();out.writerows(zones)
assert sum(z['frames'] for z in zones)==source['paired']*2
for k in ('noise_pct','bias_pct','worst_pct','adjacent_mse','change_mae'):
    row=max(parts['neo'],key=lambda a:abs(float(a[k] or 0)))
    print(k,'frame',row['frame'],round(float(row[k] or 0),4))
print('span',[(z['start'],round(z['bias_pct'],1),round(z['psnr_db'],1)) for z in zones if z['renderer']=='neo'])
