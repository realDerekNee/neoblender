"""Attribute changes across two pairs, and distinguish the radius ablation from a merge effect."""
from pathlib import Path
import numpy as np, json, csv, hashlib
d=Path(__file__).resolve().parent
old=d.parent.parent/'r11/physics/motion/video-10x'
def logs(p):
    t=(p/'log.txt').read_text()
    i=t.index('transport {')+len('transport ')
    a=json.JSONDecoder().raw_decode(t[i:])[0]
    outputs=sorted(a['outputs'],key=lambda e:e['frame'])
    assert a['motion'] and a['compensated'] and [q['frame'] for q in outputs]==list(range(17))
    return a,np.array([q['rejected_borrowed_unused'] for q in outputs])
def img(p,name):
    b=(p/(name+'.rgba')).read_bytes()
    assert len(b)==17*128*192*4
    return np.frombuffer(b,dtype=np.uint8).reshape(17,128,192,4)[...,:3].astype(float)
def summary(p,key):
    t,h=logs(p)
    values=dict(test=key,history_radius=t['radius'],motion=t['motion'],compensated=t['compensated'])
    for i,key in enumerate(('rejected','borrowed','unused')):values[key]=int(h[:,i].sum())
    ref=img(p,'reference')
    # Exclude the static background, define one common moving mask from the independent reconstruction.
    m=np.max(abs(np.diff(ref,axis=0)),axis=-1)>16
    assert 0<m.sum()<m.size
    values.update(mask_fraction=m.mean())
    for name in ('still','candidate'):
        err=np.diff(img(p,name)-ref,axis=0)**2
        for tag,sel in [('moving',m),('background',~m)]:values[name+'_'+tag+'_rms']=np.sqrt(err[sel].mean())
        values[name+'_moving_fraction']=err[m].sum()/err.sum()
    for tag in ('moving','background'):
        values[tag+'_ratio']=values['candidate_'+tag+'_rms']/values['still_'+tag+'_rms']
    return values
rows=[summary(old,'R11-archive')]
for p in sorted(d.glob('*/receipt.json')):
    if 'denoise-' in p.parent.name:continue
    meta=json.loads(p.read_text())
    if 'transport {' not in (p.parent/'log.txt').read_text():continue
    r=summary(p.parent,p.parent.name)
    assert r['history_radius']==meta['radius']
    rows.append(r)
with (d/'history.csv').open('w') as f:
    c=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
    c.writeheader();c.writerows(rows)
for r in rows:print(r['test'],r['borrowed'],round(r['moving_ratio'],4),round(r['background_ratio'],4),round(r['candidate_moving_fraction'],4))
