"""Full or explicitly partial RGB temporal proof. Never awards a linear-light speedup."""
from pathlib import Path
import csv,json,math,subprocess as sp,contextlib
import numpy as np
from PIL import Image

def sample(cur,ref,prev=None):
    if cur.shape!=ref.shape or ref.ndim!=3 or ref.shape[-1]!=3:raise ValueError('incompatible frames')
    h,w,_=ref.shape
    d=cur.astype('int16')-ref.astype('int16')
    center=np.abs(d[h//4:h*3//4,w//4:w*3//4]).mean()
    mse=float(np.square(d,dtype='float32').mean(dtype='float64'))
    m=dict(psnr_db=-10*math.log10(max(mse/255**2,1e-16)),center_mae=float(center),
           change_mae=None,adjacent_mse=None)
    if prev is not None:
        mask=np.any(np.abs(ref.astype('int16')-prev[1])>16,axis=-1)
        if mask.any():m['change_mae']=float(np.abs(d[mask]).mean())
        m['adjacent_mse']=float(np.square(d-prev[0],dtype='float32').mean(dtype='float64'))
    return m,(d,ref.astype('int16'))

def frames(path,count):
    cmd=['ffmpeg','-nostdin','-v','error','-hwaccel','none','-threads','1','-i',str(path),'-map','0:v:0',
         '-fps_mode','passthrough','-threads','1','-pix_fmt','rgb24','-f','rawvideo','pipe:1']
    size=1080*1920*3
    with sp.Popen(cmd,stdout=sp.PIPE) as proc:
        try:
            for i in range(count):
                yield np.frombuffer(proc.stdout.read(size),dtype='uint8').reshape(1080,1920,3)
            if proc.stdout.read(1) or proc.wait(timeout=30):raise ValueError('wrong frame count or ffmpeg error')
        finally:
            if proc.poll() is None:proc.terminate()

def pack(rows):
    def avg(k):
        x=[r[k] for r in rows if r[k] is not None]
        return sum(x)/len(x) if x else None
    a=avg('adjacent_mse')
    return dict(n=len(rows),pairs=sum(r['adjacent_mse'] is not None for r in rows),
                psnr_db=avg('psnr_db'),adjacent_rms=None if a is None else math.sqrt(a),
                center_mae=avg('center_mae'),change_mae=avg('change_mae'))

def main():
    import lane13 as l
    import delivery13 as a
    import proof13 as p
    a.verify();a.bind()
    d=l.o/'film'
    assert a.exclusive('film') and a.film_progress()==181
    # Only diagnose this individual movie, irrespective of unrelated still failures.
    movie=l.read(d/'temporal.json')
    assert movie['head']==l.head and movie['clean'] and l.digest(d/'temporal.mp4')==movie['movie_sha256']
    assert movie['owner']==l.read(l.o/'lease-film.json')['owner']
    saved=l.from_file(l.o/'v13','film')
    assert saved['sha256']==l.digest(l.o/'v13/film.blend')
    leases={}
    for label in a.receipts():
        if label.startswith('film'):
            assert a.exclusive(label)
            meta=l.read(l.o/('lease-'+label+'.json'))
            leases[meta['owner']]=meta
    p.verify_job(d/'neo',leases[movie['owner']])
    def control():
        for rec in sorted(d.glob('cycles-*.json')):
            c=l.read(rec)
            assert c['input_sha256']==saved['sha256']
            p.verify_job(rec.with_suffix(''),leases[c['owner']])
            l.check(c['transport'],saved)
            yield from frames(c['movie'],c['stop']-c['first'])
    refs={}
    for file in sorted(d.glob('refs*.json')):
        entries=l.read(file)
        assert len({r['job'] for r in entries})==1 and len({r['owner'] for r in entries})==1
        p.verify_job(d/entries[0]['job'],leases[entries[0]['owner']])
        for r in l.read(file):
            i=r['frame'];source=Path(r['path'])
            assert r['owner'] in leases and r['job'].startswith('filmref') and a.exclusive(r['job'])
            assert r['spp']==256 and not r['oidn'] and r['device']==[x for x in r['transport']['metal']]
            assert r['transport']['seed']==587 and r['transport']['frame']==i and i not in refs
            assert 0<=i<181 and source.resolve()==(d/'r256'/f'{i:03d}.png').resolve()
            l.check(r['transport'],saved)
            assert r['ref_sha']==l.digest(source) and r['head']==l.head
            refs[i]=source
    if not refs:raise RuntimeError('no high-sample film reference')
    previous={};rows=[]
    for i,(cy,neo) in enumerate(zip(control(),frames(d/'temporal.mp4',181),strict=True)):
        if i not in refs:
            previous.clear()
            continue
        with Image.open(refs[i]) as image:ref=np.array(image.convert('RGB'))
        for tag,frame in [('cycles',cy),('neo',neo)]:
            metrics,previous[tag]=sample(frame,ref,previous.get(tag))
            rows.append(dict(frame=i,render=tag,**metrics,source=l.digest(refs[i])))
    assert len(rows)==2*len(refs)
    info={k:pack([x for x in rows if x['render']==k]) for k in ('neo','cycles')}
    a0,b=info['neo'],info['cycles']
    full=a0['n']==181 and a0['pairs']==180
    ok=full and a0['psnr_db']>=b['psnr_db'] and a0['adjacent_rms']<=b['adjacent_rms']*1.10
    with (d/'rgb.csv').open('w') as handle:
        w=csv.DictWriter(handle,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
    info.update(full=full,display_gate=ok,linear_light=False,certified=False,head=l.head)
    l.write(info,d/'rgb.json')
    print(json.dumps(info))

if __name__=='__main__':main()
