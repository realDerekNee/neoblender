"""Recheck the production sequence, never derive a linear speedup from a movie or splice failed leases."""
from common17 import *
from receipts17 import good,job,table
from film_metrics14 import sample,pack,frames
import numpy as np
from PIL import Image
prog=bind('aux','neoblender')
src=r/'reel/v13'
d=r/'reel/film'
saved=l.from_file(src,'film')
movie=l.read(d/'temporal.json')
assert movie['owner'] in good and movie['head']==l.head and movie['clean']
assert movie['source_sha256']==l.digest(src/'film.nb')==l.digest(l.report/'round1/film2/film36.nb')
assert movie['movie_sha256']==l.digest(d/'temporal.mp4')
q=job(d/'neo',movie['owner'],l.head,l.digest(prog))
assert q['flags']['NB_ANIM_PIPELINE']==q['flags']['NB_ANIM_GPU_PIPELINE']==0
detail=movie['artifacts'][0]['details']
assert detail['frames']==181 and detail['cpu_frames']==detail['single_frame_gpu_frames']==0 and detail['gpu']
assert detail['requested_spp']==64 and detail['ms']>0
manifest=dict(tree=l.head,sha=l.digest(prog),source=movie['source_sha256'],movie=movie['movie_sha256'],owner=movie['owner'],neo=detail,segments=[],refs=[],linear=False,ratio=None)
idx=0
for f in sorted(d.glob('cycles-*.json')):
    row=l.read(f)
    if row['owner'] not in good:break
    job(f.with_suffix(''),row['owner'],l.head)
    assert row['head']==l.head and row['clean'] and row['input_sha256']==l.digest(src/'film.blend')==saved['sha256']
    assert l.digest(row['movie'])==row['movie_sha'] and row['device']==row['transport']['metal']
    assert row['spp']==96 and row['first']==idx and row['stop']-idx==len(row['times']) and min(row['times'])>0
    l.check(row['transport'],saved)
    manifest['segments'].append(row)
    idx=row['stop']
assert 0<=idx<=181
manifest['cycles_frames']=idx
manifest['cycles_s']=sum(v['seconds'] for v in manifest['segments']) if idx==181 else None
refs={}
for f in sorted(d.glob('refs-*.json')):
    rows=l.read(f)
    if not rows or rows[0]['owner'] not in good:continue
    job(d/rows[0]['job'],rows[0]['owner'],l.head)
    for rec in rows:
        i=rec['frame']
        assert rec['head']==l.head and rec['job']==rows[0]['job']==good[rec['owner']]
        assert 0<=i<181 and i not in refs and rec['ref_sha']==l.digest(rec['path'])
        assert rec['transport']['seed']==587 and rec['spp']==256 and not rec['oidn']
        assert rec['transport']['frame']==i and rec['device']==rec['transport']['metal']
        l.check(rec['transport'],saved)
        refs[i]=Path(rec['path'])
        manifest['refs'].append(rec)
l.write(manifest,r/'film-evidence.json')
print('complete frames',181,idx,len(refs),'all-in seconds',detail['ms']/1000,manifest['cycles_s'])
if idx==181 and refs:
    def control():
        for obj in manifest['segments']:
            yield from frames(obj['movie'],obj['stop']-obj['first'])
    prev={}
    rgb=[]
    for i,(a,b) in enumerate(zip(control(),frames(d/'temporal.mp4',181),strict=True)):
        if i not in refs:
            prev.clear()
            continue
        with Image.open(refs[i]) as fp:target=np.array(fp.convert('RGB'))
        for engine,img in [('cycles',a),('neo',b)]:
            val,prev[engine]=sample(img,target,prev.get(engine))
            rgb.append(dict(frame=i,engine=engine,**val))
    assert i==180 and len(rgb)==2*len(refs)
    info={z:pack([t for t in rgb if t['engine']==z]) for z in ('cycles','neo')}
    a,b=info['neo'],info['cycles']
    full=a['n']==181 and a['pairs']==180
    info.update(complete=full,linear=False,ratio=None,display_gate=full and a['psnr_db']>=b['psnr_db'] and a['adjacent_rms']<=b['adjacent_rms']*1.1)
    table(rgb,r/'film-frames.csv')
    l.write(info,r/'film-display.json')
    print(info)
