"""Read-only feasibility check. Never render a candidate, inspect pixels, or export a picture."""
import bpy, os, json, resource, time, sys, hashlib
from pathlib import Path
p=Path(__file__).resolve().parent
specs=json.loads((p/'sources.json').read_text())
key,action=sys.argv[sys.argv.index('--')+1:]
src=p.parents[3]/'.scene-library/dl'/specs[key]['source']
assert action in ('open','cost') and src.resolve(strict=True).is_relative_to((p.parents[3]/'.scene-library/dl').resolve())
assert Path('/Users/dereknee/Documents/flowith/.gpu-bench.lock').read_text().strip()==os.environ['INTEGRATED_LOCK_OWNER']
def rss():return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
t=time.perf_counter()
ret=bpy.ops.wm.open_mainfile(filepath=str(src),load_ui=False,use_scripts=False)
assert 'FINISHED' in ret
scene=bpy.context.scene
r=scene.render
c=scene.cycles
source_wh=[r.resolution_x,r.resolution_y,r.resolution_percentage]
ids=list(bpy.data.libraries)
def missing(x):
    if not x.filepath or getattr(x,'packed_file',None):return False
    resolved=Path(bpy.path.abspath(x.filepath,library=getattr(x,'library',None)))
    return not resolved.exists()
img=[i for i in bpy.data.images if i.source=='FILE']
x=dict(scene=key,source=specs[key],blender=bpy.app.version_string,version=bpy.app.build_hash.decode(),frame=scene.frame_current,cam=bool(scene.camera),author_engine=r.engine,original=source_wh,original_spp=c.samples,original_compositor=r.use_compositing,objects=len(scene.objects),libraries=len(ids),missing_libraries=sum(missing(a) for a in ids),missing_external_images=sum(missing(a) for a in img),open_s=time.perf_counter()-t,open_peak_bytes=rss(),owner=os.environ['INTEGRATED_LOCK_OWNER'],action=action,eligible=False)
# Inventory missing links only. Do not inspect rendered pixels or alter file paths.
x['unresolved']=[dict(name=i.name,basename=Path(i.filepath).name,users=i.users) for i in img if missing(i)]
print('ASSET_OPEN '+json.dumps(x),flush=True)
if action=='cost':
    assert scene.camera
    r.engine='CYCLES'
    pref=bpy.context.preferences.addons['cycles'].preferences
    pref.compute_device_type='METAL'
    pref.get_devices()
    for dev in pref.devices: dev.use=dev.type=='METAL' and 'M4 Pro' in dev.name
    x['devices']=[dev.name for dev in pref.devices if dev.use]
    assert len(x['devices'])==1
    c.device='GPU'
    c.use_denoising=False
    c.denoising_use_gpu=False
    c.use_adaptive_sampling=False
    c.use_animated_seed=False
    if hasattr(c,'use_sample_subset'):c.use_sample_subset=False
    r.use_persistent_data=True
    r.use_compositing=False
    r.use_sequencer=False
    r.use_border=False
    r.use_multiview=False
    r.threads_mode='FIXED';r.threads=3
    r.use_stamp=False
    if hasattr(c,'time_limit'):c.time_limit=0.
    for v in scene.view_layers:
        if hasattr(v,'samples'):v.samples=0
    # Keep the source aspect, with the same maximum raster for every holdout.
    scale=min(1920/source_wh[0],1080/source_wh[1])
    r.resolution_x=round(source_wh[0]*scale);r.resolution_y=round(source_wh[1]*scale);r.resolution_percentage=100
    x.update(width=r.resolution_x,height=r.resolution_y,controls=[c.sample_clamp_direct,c.sample_clamp_indirect,c.blur_glossy],limits=[c.max_bounces,c.glossy_bounces,c.diffuse_bounces,c.transmission_bounces,c.volume_bounces,c.transparent_max_bounces])
    x['times']=[]
    for j in range(1 if key in ('spring','junk-shop') else 2):
        c.samples=1 if key in ('spring','junk-shop') else 16
        c.seed=65027+1709*j
        t=time.perf_counter()
        assert 'FINISHED' in bpy.ops.render.render(write_still=False,animation=False)
        elapsed=time.perf_counter()-t
        assert c.device=='GPU' and not c.use_denoising and not c.use_adaptive_sampling and c.samples==(1 if key in ('spring','junk-shop') else 16)
        x['times'].append(dict(seed=c.seed,n=c.samples,s=elapsed,peak_bytes=rss()))
        print('ASSET_METAL '+json.dumps(x),flush=True)
