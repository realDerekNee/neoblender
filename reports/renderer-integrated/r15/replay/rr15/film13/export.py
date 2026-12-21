"""In one fresh, background Blender instance. No Studio daemon, no pre-existing film.blend."""
import bpy,json,sys,hashlib
from pathlib import Path
root=Path.cwd()
out=Path(sys.argv[-1])
sys.path[:0]=[str(root/'neoblender_bridge'),str(root/'bench/integrated')]
from compiler import compile_scene
from scene_profile import flag,CONTROLS,LIMITS
z=json.loads((out/'source.json').read_text())
src=Path('.integrate/rr15/film13/scene.json')
assert hashlib.file_digest(src.open('rb'),'sha256').hexdigest()==z['inputs'][str(src)]
v=json.loads(src.read_text())
assert v['environment']['preset']=='solid' and v['cameras'] and not v['cameras'][0].get('auto_frame')
assert v['render_settings']=={'clamp_indirect':30.0,'filter_glossy':1.0}
assert len(v['ray_visibility'])==5
p=out/'film.blend'
if not p.exists():
    compile_scene(v,out_blend=str(p))
bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False)
s=bpy.context.scene
assert (s.frame_start,s.frame_end,s.render.fps)==(0,180,30)
keys=CONTROLS+LIMITS+('caustics_reflective','caustics_refractive','min_light_bounces','min_transparent_bounces','seed')
saved=dict(name='film',path=str(p),sha256=hashlib.file_digest(p.open('rb'),'sha256').hexdigest(),blender=bpy.app.version_string,view=s.view_settings.view_transform,scene=s.name,**{k:getattr(s.cycles,k) for k in keys})
assert saved['sample_clamp_indirect']==30 and saved['blur_glossy']==1
print('V13',flag(saved))
t=out/'saved-controls.json'
if t.exists():assert json.loads(t.read_text())==dict(film=saved)
else:t.write_text(json.dumps(dict(film=saved),indent=2))
