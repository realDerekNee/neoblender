"""Numerical diagnostics only: 12 verified seeds (or chunks). Never write a scoring reference."""
import sys,os,hashlib,json
import numpy as np
import OpenEXR, PyOpenColorIO as ocio
from pathlib import Path
q=Path(__file__).resolve().parent
o=q.parent
rt=Path('/Applications/Blender.app/Contents/Resources/5.3/datafiles/colormanagement/config.ocio')
cfg=ocio.Config.CreateFromFile(str(rt))
cpu=cfg.getProcessor(ocio.ROLE_SCENE_LINEAR,'sRGB','AgX',ocio.TRANSFORM_DIR_FORWARD).getDefaultCPUProcessor()
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,x,blobs):
    assert np.isfinite(x).all()
    signed=x.mean(axis=(0,1))
    raw=np.ascontiguousarray(x,dtype=np.float32)
    cpu.applyRGB(raw)
    values=np.clip(np.rint(raw*255),0,255).astype(np.uint8)
    np.save(q/(name+'-analysis.npy'),values)
    meta=dict(analysis_only=True,source=(o/'revision.txt').read_text().strip(),config=digest(rt),space='AgX sRGB None, EV0 gamma1',signed_means=signed.tolist(),inputs={p.name:digest(p) for p in blobs})
    (q/(name+'-proof.json')).write_text(json.dumps(meta,indent=2)+'\n')
    print(name,signed)
src=o/'references/perfume_glass'
for i in range(3):
    text=(src/f'part-{i}.log').read_text()
    assert 'DISCARD' not in text and 'end 78377 0' in text
    row,=[json.loads(l.split(' ',1)[1]) for l in text.splitlines() if l.startswith('BLOCKS_OK ')]
    assert row['start']==2048*i and row['end']==2048*(i+1)
    assert row['transport']['controls']==[0,10,1] and row['transport']['depth']==[12,4,4,12,0,8]
paths=[src/f'chunks/chunk_{i*512:06d}_512.exr' for i in range(12)]
assert len({digest(p) for p in paths})==12
total=np.zeros((720,1280,3),np.float64)
for p in paths:
    with OpenEXR.File(str(p),separate_channels=True) as f:
        total+=np.stack([f.channels()[k].pixels for k in 'RGB'],axis=-1)
save('perfume6144',total/12,paths)
c=Path('target/production/classroom/int10')
paths=[c/f'cycles_512r.{i}.linear' for i in range(3)]
assert [seed for i in range(3) for seed in json.loads((c/f'cycles_512r.p{i}.json').read_text())['seeds']]==list(range(117,129))
total=sum(np.fromfile(p,'<f8').reshape((1080,1920,4))[::-1,:,:3] for p in paths)
save('classroom384',total/12,paths)
