"""Single full-frame, untimed Cycles Metal ray count. Fails closed unless the probe runs."""
from pathlib import Path
import sys,os,json,hashlib,runpy,math
import bpy,_cycles,numpy as np,OpenEXR
q=Path(__file__).resolve().parent
private=Path('.integrate/cycles10').resolve()
(private/'cache').mkdir(exist_ok=True)
_cycles.init(str(private),str(private/'cache'),bpy.app.background)
src=Path('bench/production/cycles.py').resolve()
sys.path.insert(0,str(src.parent))
# Use the stock baseline setup up to the optional cycles pass probe.
setup=src.read_text().split('probe = job.get(')[0]
exec(compile(setup,str(src),'exec'),globals())
assert (r.resolution_x,r.resolution_y)==(1920,1080)
assert c.samples==32 and c.seed==42 and not c.use_denoising and not c.use_adaptive_sampling
assert profile=='scene' and (c.min_light_bounces,c.min_transparent_bounces)==(0,0)
assert r.resolution_x*r.resolution_y%128==0
if hasattr(c,'use_auto_tile'):c.use_auto_tile=False
if hasattr(c,'tile_size'):c.tile_size=2048
assert len([v for v in sc.view_layers if v.use])==1
v=next(v for v in sc.view_layers if v.use)
assert not any(a.type=='VALUE' for a in v.aovs)
aov=v.aovs.add()
aov.name='NBQuery'
aov.type='VALUE'
if hasattr(r.image_settings,'media_type'):r.image_settings.media_type='MULTI_LAYER_IMAGE'
else:r.image_settings.file_format='OPEN_EXR_MULTILAYER'
r.image_settings.color_mode='RGBA'
r.image_settings.color_depth='32'
r.image_settings.exr_codec='ZIP'
print('PATH_PRE',devices,profile,effective,path_limits,c.samples,c.seed,flush=True)
assert bpy.ops.render.render()=={'FINISHED'}
assert effective==transport() and path_limits==bounces() and c.seed==42 and c.samples==32
tmp=private/'hist.exr'
bpy.data.images['Render Result'].save_render(str(tmp),scene=sc)
with OpenEXR.File(str(tmp),separate_channels=True) as im:
    channels=im.channels()
    print('AOVs',list(channels),flush=True)
    k,=[k for k in channels if '.NBQuery.' in k]
    buf=channels[k].pixels.astype(np.float64)
    assert buf.shape==(1080,1920)
    bins=np.rint(buf.reshape((-1,128)).sum(axis=0)*c.samples).astype('int64')
    meta=buf.reshape((-1,128))[:,96:105]
    print('AOV before validation',bins[:20],meta[0],flush=True)
    assert np.all(meta==meta[0]) and meta[0,-1]==123
    assert bins[0]==1080*1920*c.samples and sum(bins[:32])==sum(bins[32:64])
    hist=dict(hop=bins[:32].tolist(),depth=bins[32:64].tolist(),terminal=bins[64:96].tolist(),kernel=meta[0,:8].astype(int).tolist(),transparent_cap=int(bins[105]),roulette=bins[106:126].tolist()+[0]*12)
    print('NB_CYCLES_HIST',json.dumps(dict(job,blender=bpy.app.version_string,applied_profile=profile,controls=effective,source_controls=original,transport_depth=depth,path_limits=path_limits,histogram=hist,device=devices,diagnostic_only=True)),flush=True)
    np.savez_compressed(q/'raw.npz',stripes=buf.reshape((-1,128)))
tmp.unlink()
