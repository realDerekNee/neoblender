"""F036 render: independent seeds for timing and reference. No IO or estimated overhead in timer."""
import sys,os
from pathlib import Path
import numpy as np
path=Path('bench/volume/v2/ref_blender.py').resolve()
text=path.read_text().split('def draw(n, seed):')[0]
exec(compile(text,str(path),'exec'),dict_scope:=dict(__file__=str(path),__name__='__main__'))
globals().update(dict_scope)
clock=bool(int(os.environ['INTEGRATED_VOLUME_TIMED']))
assert sc.render.engine=='CYCLES' and len(devices)==1 and 'Apple M4 Pro' in devices[0] and c.device=='GPU'
assert os.environ['NB_VOLUME_PROFILE']=='scene' and samples==1024 and clock and index==0 and total==1 and c.volume_bounces==0
assert not c.use_denoising and not c.use_adaptive_sampling
target=dst/'mean.npy'
# Each .npy holds the exact 1024-spp result, oriented as the final display image.
c.seed=(17431 if clock else 117)+index*7919
c.samples=samples
assert c.samples==1024 and c.seed==17431 and not c.use_adaptive_sampling and not c.use_denoising
before=profile()
t=time.perf_counter()
if bpy.ops.render.render()!={'FINISHED'}:raise RuntimeError('incomplete render')
ms=(time.perf_counter()-t)*1000
assert before==actual==profile() and c.device=='GPU' and c.samples==samples
assert not c.use_denoising and not c.use_adaptive_sampling and c.seed==17431
bpy.data.images['Render Result'].save_render(str(p),scene=sc)
im=bpy.data.images.load(str(p),check_existing=False)
buf=np.empty((h,w,4),np.float32)
im.pixels.foreach_get(buf.ravel())
assert np.isfinite(buf).all() and buf[:,:,:3].max()>0
np.save(dst/f'sample{index:03d}.npy',buf[::-1,:,:3].copy())
bpy.data.images.remove(im)
p.unlink()
print('V2JSON',json.dumps(dict(ms=ms,seed=c.seed,spp=c.samples,width=w,height=h,renders=1,adaptive=c.use_adaptive_sampling,denoise=c.use_denoising,transport=actual,device=devices,version=bpy.app.build_hash.decode(),view=sc.view_settings.view_transform)))
