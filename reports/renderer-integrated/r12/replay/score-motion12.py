"""Same 17 frames. Cross-score common controls and report every pair, including negative changes."""
import sys,json,csv,hashlib
from pathlib import Path
import numpy as np
sys.path.insert(0,'bench/integrated')
from locked import REPORT
from stills import digest
o=REPORT/'integrated/r12'
out=o/'motion'
old=o.parent/'r11/physics/motion/video-10x'
def samples(base,tag):
    f=base/(tag+'.rgba')
    if (base/'receipt.json').exists():assert digest(f)==json.loads((base/'receipt.json').read_text())[tag]
    return np.fromfile(f,'u1').reshape(17,128,192,4)[...,:3].astype(np.float64)
def write(f,rows):
    if not rows:return
    with f.open('w') as t:
        w=csv.DictWriter(t,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def save(f,d):
    f.parent.mkdir(parents=True,exist_ok=True); f.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def db(e):return 20*np.log10(255/np.sqrt(np.mean(e*e,axis=(1,2,3))))
def rms(e):return float(np.sqrt(np.mean(np.diff(e,axis=0)**2)))
data=[]; frames=[]; delta=[]
for p in sorted(out.glob('*/receipt.json')):
    alias=p.parent.name;meta=json.loads(p.read_text())
    log=(p.parent/'log.txt').read_text()
    assert 'cpu_frames: 0' in log and 'frames_rendered: 17' in log
    assert not any(x in log for x in ('GPU Hang','kIOGPU','DISCARD','CPU fallback'))
    controls=out/('merged-r11' if 'r11' in alias else 'merged-r12')
    if not (controls/'receipt.json').exists():continue
    img=samples(p.parent,'candidate')
    for setting,q in [('own',p.parent),('shared',controls)]:
        ref=samples(q,'reference');base=samples(q,'still')-ref;e=img-ref
        a,b=db(base),db(e)
        v=dict(match=int(sum(b>=a)),still_db=float(a.mean()),candidate_db=float(b.mean()),still_rms=rms(base),candidate_rms=rms(e),ratio=rms(e)/rms(base),ok=bool(np.all(b>=a) and rms(e)<=1.1*rms(base)))
        data.append(dict(test=alias,controls=setting,head=meta['head'],radius=meta['radius'],**v))
        if setting=='own':
            save(p.parent/'summary.json',v)
            if alias in ('merged-r12','denoise-r12','merged-r12-zero'):
                key={'merged-r12':'video-10x','denoise-r12':'video-denoise','merged-r12-zero':'radius0'}[alias]
                save(o/'physics/motion'/key/'summary.json',dict(**v,head=meta['head'],source=str(p.relative_to(o))))
        for i in range(17):
            row=dict(test=alias,controls=setting,frame=i,still_db=a[i],candidate_db=b[i],passed=bool(b[i]>=a[i]))
            for tag,err in [('still',base),('candidate',e)]:
                mask=np.max(abs(ref[i]-ref[i-1]),-1)>16 if i else None
                row[tag+'_central_mae']=np.mean(abs(err[i,32:96,48:144]))
                row[tag+'_moving_mae']=np.mean(abs(err[i][mask])) if i and mask.any() else ''
                row[tag+'_rms']=rms(err[i-1:i+1]) if i else ''
            frames.append(row)
    if alias.startswith('source') or alias=='merged-r11':
        other=old if alias=='merged-r11' else out/alias.replace('source','merged')
        if not (other/'candidate.rgba').exists():continue
        for k in ('reference','still','candidate'):
            xy=np.abs(samples(p.parent,k)-samples(other,k))
            delta.append(dict(a=alias,b=other.name,file=k,hash_a=meta[k],hash_b=digest(other/(k+'.rgba')),changed_pixels=int((xy.max(axis=-1)>0).sum()),frames=int((xy.max(axis=(1,2,3))>0).sum()),mae=xy.mean(),max=int(xy.max())))
write(out/'summary.csv',data);write(out/'frames.csv',frames);write(out/'pair.csv',delta)
for r in data:
    if r['controls']=='shared':print(r['test'],r['match'],round(r['ratio'],6))
