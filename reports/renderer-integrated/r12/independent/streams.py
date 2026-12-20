"""CPU-only AgX reproduction from raw Cycles buffers. Use Blender's own bundled OCIO, no denoiser."""
import json,sys,hashlib
import numpy as np
import PyOpenColorIO as ocio
from pathlib import Path
rt=Path('/Applications/Blender.app/Contents/Resources/5.3/datafiles/colormanagement/config.ocio')
cpu=ocio.Config.CreateFromFile(str(rt)).getProcessor(ocio.ROLE_SCENE_LINEAR,'sRGB','AgX',ocio.TRANSFORM_DIR_FORWARD).getDefaultCPUProcessor()
o=Path(__file__).resolve().parents[1]
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(p):return json.loads(p.read_text())
for s in ('classroom','monster'):
    d=o/'independent'/s
    p=Path('.integrate/r12-cross')/s
    raw=load(p/'state.json')
    z=load(d/'check.json')
    assert z['spp_per_side']==2816 and z['raw_sha256']==digest(p/raw['file']) and z['source']==s
    h,w=1080,z['width']
    large=np.fromfile(p/raw['file'],'<f8').reshape((2,h,w,3))
    def develop(v):
        im=np.ascontiguousarray(v[::-1]*2**z['settings']['exposure'],dtype=np.float32)
        cpu.applyRGB(im)
        return np.clip(np.rint(im*255),0,255).astype(np.uint8)
    for k in range(2):np.save(p/f'check-{k}.npy',develop(large[k]/88))
    if 'local_seeds' not in z:continue
    b=Path('target/production')/s/'int12'
    meta=load(b/'cycles_512r.json')
    assert z['local_seeds']==meta['seeds'] and not set(z['seeds']) & set(z['local_seeds'])
    small=np.zeros_like(large)
    for i in range(4):
        f=b/f'cycles_512r.{i}.linear'
        assert digest(f)==meta['linear_sha256'][i]
        small[i%2]+=np.fromfile(f,'<f8').reshape(h,w,4)[:,:,:3]
    assert np.isfinite(small).all()
    np.save(p/'check-512.npy',develop(small.sum(0)/16))
    # Six 512-spp groups per side. A and B never share even one seed.
    # Preserve the fresh local 512-spp gate. These arrays supply a second gate only.
    a=large+small
    images=[develop(x/96) for x in a]
    for k,im in enumerate(images):np.save(p/f'all-{k}.npy',im)
    q=10*np.log10(255**2/np.mean((images[0].astype(np.float64)-images[1])**2))
    keys=dict(profile='scene',linear_clamp_filter=z['settings']['controls'],bounds=z['saved_depth'],cross_db=float(q),
              spp_each=3072,local_each=256,auxiliary_each=2816,ocio_sha256=digest(rt),groups_sha256=[digest(p/f'all-{k}.npy') for k in range(2)],
              mean_rgb=(a.mean(axis=(1,2))/96).tolist(),seeds=[[seed for i,seed in enumerate(z['seeds']) if i%2==k]+[seed for i,seed in enumerate(z['local_seeds']) if (i//4)%2==k] for k in range(2)])
    assert not (set(keys['seeds'][0])&set(keys['seeds'][1])) and all(len(set(ss))==96 for ss in keys['seeds'])
    (d/'streams.json').write_text(json.dumps(keys,indent=2,allow_nan=False))
    print(s,'independent 3072-spp streams',q)
