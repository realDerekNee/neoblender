"""Offline diagnostic. Partition the measured squared residual exactly. Never choose a setting here."""
from pathlib import Path
from hashlib import sha256, file_digest
import csv, json, math
import numpy as np

D=Path(__file__).resolve().parent
def table(path):
    with (D/path).open() as fp:
        return list(csv.DictReader(fp))

def load(path, shape=None):
    with path.open('rb') as fp: digest=file_digest(fp,'sha256').hexdigest()
    img = np.load(path,allow_pickle=False) if path.suffix=='.npy' else np.fromfile(path,dtype='<f4').reshape(shape)
    assert np.isfinite(img).all() and img.ndim==3 and img.shape[2]==3
    if shape: assert img.shape==shape
    return img.astype('f8'),digest

def multi(parts,shape=None):
    chunks=[]; total=0.
    for path in parts:
        data,digest=load(path,shape)
        chunks.append(digest)
        total=total+data
    assert len(chunks)==len(set(chunks))>1
    return total/len(chunks),sha256(''.join(chunks).encode()).hexdigest()

def arrays(s,ct,nt):
    if s=='water':
        root=D/s
        ref=load(root/'raw/linear.npy')
        cy=load(root/'cycles/water.f32',ref[0].shape)
    elif s=='volume':
        root=D/s
        ref=multi([root/f'reference/sample{i:03d}.npy' for i in range(8)])
        cy=multi([root/f'cycles/sample{i:03d}.npy' for i in range(4)])
    elif s in ('phone_dark','speaker_light'):
        root=D/'stills'/s
        owner={'phone_dark':'r12','speaker_light':'r14'}[s]
        ref=load(D.parents[1]/owner/'references'/s/'common.npy')
        cy=load(root/'cycles'/f"{s}_{ct['cap']}spp.f32",ref[0].shape)
    elif s in ('monster','classroom','spring','junk'):
        root=D/'huge'/s
        cfg,=[r for r in table('controls.csv') if r['scene']==s and r['cap']==nt[0]['cap']]
        shape=(int(cfg['height']),int(cfg['width']),3)
        ref=multi([root/f'ref/256-{i}.rgb' for i in (233,9941)],shape)
        cy=load(root/'cycles/32-17431.rgb',shape)
    else:
        raise ValueError(s)
    def path_for(t):
        if s in ('water','volume'):
            path,=(root/('neo-'+t['seed'])).glob('*.f32')
            return path
        if s in ('phone_dark','speaker_light'):
            return root/f"{t['tag']}-{t['cap']}-{t['seed']}"/f"{s}_{t['cap']}spp.f32"
        return root/('post-12' if t['tag']=='production' else 'post')/'2.rgb'
    assert cy[1]==ct['raw'] and ref[1]==ct['ref']
    yield ct,cy[0],ref[0]
    for trial in nt:
        arr,h=load(path_for(trial),ref[0].shape)
        assert trial['ref']==ref[1] and trial['raw']==h
        yield trial,arr,ref[0]

def partition(x,r,t):
    # Normalize per-channel sums to the square of the percentage used by the official scorer.
    d=x-r
    mean=d.mean(axis=(0,1),keepdims=True)
    d-=mean
    factor=1e4/np.sum(r*r)
    total=np.sum(d*d)*factor
    H,W,_=d.shape
    ys=np.arange(0,H,8);xs=np.arange(0,W,8)
    sums=np.add.reduceat(np.add.reduceat(d,ys,axis=0),xs,axis=1)
    counts=np.minimum(8,H-ys)[:,None]*np.minimum(8,W-xs)[None,:]
    between=np.sum(sums*sums/counts[...,None])*factor
    within=total-between
    assert min(within,between)>=0
    assert math.isclose(math.sqrt(total),float(t['noise_pct']),abs_tol=3e-8,rel_tol=0)
    assert math.isclose(100*mean.mean()/r.mean(),float(t['bias_pct']),abs_tol=3e-8,rel_tol=0)
    assert math.isclose(100*max(abs(mean.ravel()/r.mean(axis=(0,1)))),float(t['worst_pct']),abs_tol=3e-8,rel_tol=0)
    return dict(scene=t['scene'],tag=t['tag'],seed=t['seed'],cap=t['cap'],width=W,height=H,
                noise_pct=math.sqrt(total),between_sq=between,within_sq=within,total_sq=total,
                between_share_pct=100*between/total,reference=t['ref'],raw=t['raw'],build=t['head'])

def main():
    reg=json.loads((D/'registry.json').read_text())
    selected=json.loads((D/'verified.json').read_text())
    out=[]
    for scene in reg['suite']:
        if scene in ('film','perfume_glass'): continue
        rows=table(scene+'-trials.csv')
        cy,=[r for r in rows if r['tag']=='cycles']
        cfg=selected.get(scene,dict(tag='transport',cap={'water':256,'volume':640}.get(scene)))
        neo=[r for r in rows if r['tag']==cfg['tag'] and int(r['cap'])==cfg['cap']]
        expected={'water':3,'phone_dark':3,'speaker_light':3}.get(scene,1)
        assert len(neo)==expected
        for t,x,r in arrays(scene,cy,neo):
            assert t['head']==reg['head'] and t['clean']=='True' and t['owner']==cy['owner']
            row=partition(x,r,t)
            out.append(row)
            print(scene,t['tag'],t['seed'],*[round(float(row[k]),5) for k in ['noise_pct','between_sq','within_sq','total_sq','between_share_pct']])
    assert len(out)==22
    with (D/'residuals.csv').open('w') as fp:
        writer=csv.DictWriter(fp,fieldnames=list(out[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(out)
if __name__=='__main__':main()
