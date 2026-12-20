"""Same-input, untimed paired diagnostics. This process runs only under the GPU FIFO client."""
from pathlib import Path
import json,hashlib,sys,bpy
dest,name,output,base=sys.argv[sys.argv.index('--')+1:]
sys.path.insert(0,str(Path(base).resolve()/'bench/integrated'))
from product_controls import check, receipt
from scene_profile import from_file
root=Path(dest)
saved=from_file(root.parent.parent,name)
path=Path(bpy.data.filepath)
with path.open('rb') as stream: assert hashlib.file_digest(stream,'sha256').hexdigest()==saved['sha256']
s=bpy.context.scene
assert bpy.app.version_string==saved['blender'] and s.name==saved['scene'] and saved['view']==s.view_settings.view_transform
prefs=bpy.context.preferences.addons['cycles'].preferences
prefs.compute_device_type='METAL'
prefs.get_devices()
for dev in prefs.devices:dev.use=dev.type=='METAL'
if hasattr(prefs,'metalrt'):prefs.metalrt='ON'
r=s.render
r.engine='CYCLES'
r.resolution_percentage=100
r.resolution_x,r.resolution_y=(1280,720) if name in ('phone_dark','speaker_light') else (640,360)
r.dither_intensity=0
r.use_persistent_data=True
r.image_settings.file_format='PNG'
r.image_settings.color_mode='RGB'
r.image_settings.color_depth='8'
r.image_settings.compression=0
c=s.cycles
c.device='GPU'
c.samples=256
c.seed=19937
c.use_adaptive_sampling=False
c.use_denoising=False
frames=(0,90,180) if name=='film' else (s.frame_start,)
if name=='film':assert (s.frame_start,s.frame_end)==(0,180)
rows=[]
for frame in frames:
    s.frame_set(frame)
    mode=check(receipt(s,prefs),saved)
    f=root/f'{name}-check-{frame:03d}.png'
    assert not f.exists()
    r.filepath=str(f)
    assert bpy.ops.render.render(write_still=True)=={'FINISHED'}
    assert mode==check(receipt(s,prefs),saved) and c.samples==256 and not c.use_denoising and not c.use_adaptive_sampling
    rows.append(dict(mode=mode,path=f.name,sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
print('CYCLES_CHECK '+json.dumps(dict(spp=c.samples,source=saved['sha256'],blender=bpy.app.version_string,images=rows)),flush=True)
