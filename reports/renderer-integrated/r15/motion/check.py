"""Recheck the independent R1 moving object against the matched 64 spp per-frame baseline."""
from pathlib import Path
import sys,csv,hashlib,json
import numpy as np
sys.path.insert(0,'.integrate/rr15')
import proof13 as p, delivery13 as a, lane13 as l
from film_metrics14 import sample,pack
r=Path(__file__).resolve().parent
a.verify()
lease=l.read(r/'lease-motion.json')
q=(r/'queue.log').read_text().splitlines()
assert [line.split()[1:3] for line in q]==[[v,'motion'] for v in ['REQUEST','TAKE','END','RETURN']]
assert q[-1].endswith(' 0') and all(line.split()[-1]==lease['owner'] for line in q[1:3])
assert 0<int(q[2].split()[0])-int(q[1].split()[0])<lease['limit']<=570
assert lease['exclusive'] and lease['head']==a.f.FROZEN
def save(k,v):
    with (r/k).open('w') as out:
        w=csv.DictWriter(out,fieldnames=v[0],lineterminator='\n')
        w.writeheader();w.writerows(v)
frames=[];summary=[]
for alias in ('transport','denoise','transport-zero'):
    d=r/alias
    req,msg=p.verify_job(d,lease)
    meta=l.read(d/'receipt.json')
    assert meta['owner']==lease['owner'] and meta['head']==lease['head']
    assert meta['scene_sha']==l.digest(r/'input.json') and meta['program']==req['program']
    assert 'cpu_frames: 0' in msg and 'frames_rendered: 17' in msg
    def read(tag):
        src=d/(tag+'.rgba')
        assert l.digest(src)==meta[tag]
        return np.fromfile(src,dtype=np.uint8).reshape(17,128,192,4)[:,:,:,:3]
    ref=read('reference')
    data={}
    for renderer in ('still','candidate'):
        previous=None;rows=[]
        for i,frame in enumerate(read(renderer)):
            v,previous=sample(frame,ref[i],previous)
            rows.append(dict(variant=alias,renderer=renderer,frame=i,**v))
        frames.extend(rows)
        data[renderer]=rows
    im=pack(data['candidate']);ctrl=pack(data['still'])
    assert im['pairs']==ctrl['pairs']==16
    wins=sum(x['psnr_db']>=c['psnr_db'] for x,c in zip(data['candidate'],data['still'],strict=True))
    ratio=im['adjacent_rms']/ctrl['adjacent_rms']
    row=dict(variant=alias,matching_frames=wins,total=17,still_db=ctrl['psnr_db'],candidate_db=im['psnr_db'],still_temporal_rms=ctrl['adjacent_rms'],candidate_temporal_rms=im['adjacent_rms'],temporal_ratio=ratio,still_center_mae=ctrl['center_mae'],candidate_center_mae=im['center_mae'],still_moving_mae=ctrl['change_mae'],candidate_moving_mae=im['change_mae'],passes=wins==17 and ratio<=1.10,head=lease['head'])
    print(alias,wins,round(ratio,6));summary.append(row)
save('frames.csv',frames);save('summary.csv',summary)
