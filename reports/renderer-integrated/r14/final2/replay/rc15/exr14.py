"""Independent verification of Cycles 512-spp segments, CPU only. Requires OpenEXR 3.5.5."""
from pathlib import Path
import hashlib,OpenEXR,numpy as np,csv,json
base=Path('../../neoblender-renderer/integrated/r14/final2/references/speaker_light')
files=sorted((base/'chunks').glob('*.exr'))
assert len(files)==16
rows=[];total=np.zeros((720,1280,3),dtype=np.float64)
for p in files:
    frame=OpenEXR.File(str(p))
    a=frame.channels()['RGBA'].pixels
    assert a.shape==(720,1280,4) and a.dtype==np.float32 and np.isfinite(a).all() and np.all(a[:,:,3]==1)
    rgb=np.ascontiguousarray(a[:,:,:3]);total+=rgb
    src=base if int(p.stem.split('_')[1])>=12288 else base.parents[2]/'r13/references/speaker_light'
    k=int(p.stem.split('_')[1]);block=json.loads((src/f'part-{k//1024*1024:05d}.json').read_text())
    assert hashlib.sha256(p.read_bytes()).hexdigest()==block['hashes'][p.name]
    rows.append(dict(offset=k,mean32=float(np.ascontiguousarray(a[::-1])[:,:,:3].mean()),mean64=float(rgb.mean(dtype=np.float64)),
              peak=float(np.max(rgb)),pixels=hashlib.sha256(rgb).hexdigest(),zeros=int(np.count_nonzero(rgb.max(axis=2)==0))))
med=float(np.median([r['mean64'] for r in rows]))
for r in rows:
    r.update(relative_pct=100*(r['mean64']/med-1),consistent=abs(r['mean64']-med)<=.002*abs(med)+1e-4)
with (base/'pixels.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader();w.writerows(rows)
for col in ['mean32','mean64','pixels','consistent','zeros']:
    print(col,len({x[col] for x in rows}),'distinct', [x['offset'] for x in rows if sum(y[col]==x[col] for y in rows)>1] if col.startswith('mean') else '')
assert len({r['pixels'] for r in rows})==len({r['mean64'] for r in rows})==16 and all(r['consistent'] for r in rows)
x=(total/16).astype('<f4')
print('expected RGB',hashlib.sha256(x).hexdigest(),'OpenEXR',OpenEXR.__version__)
if (base/'common.npy').exists():assert np.array_equal(np.load(base/'common.npy'),x)
