"""Read only, no rendering. Capture the saved Cycles profile, including all bounce classes."""
from pathlib import Path
import json,hashlib,bpy
out=Path(__file__).resolve().parent; studio=out.parents[1]/'round1'
paths={s:studio/'eq5/blend'/(s+'.blend') for s in ('phone_dark','perfume_glass','speaker_light')}
paths.update(film=studio/'film/film.blend',water=Path('../nb-caustics/target/caustics/water.blend'),classroom=Path('target/scenes/classroom/classroom.blend'),monster=Path('target/scenes/monster_under_the_bed_sss_demo_by_metin_seven.blend'))
rows={}
keys='sample_clamp_direct sample_clamp_indirect blur_glossy max_bounces glossy_bounces diffuse_bounces transmission_bounces volume_bounces transparent_max_bounces min_light_bounces min_transparent_bounces caustics_reflective caustics_refractive seed'.split()
for name,p in paths.items():
    p=p.absolute()
    assert p.is_file(),p
    bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False)
    s=bpy.context.scene
    print('SAVED',name,flush=True)
    rows[name]=dict(name=name,path=str(p),sha256=hashlib.file_digest(p.open('rb'),'sha256').hexdigest(),blender=bpy.app.version_string,view=s.view_settings.view_transform,scene=s.name,**{k:getattr(s.cycles,k) for k in keys})
    (out/'saved-controls.json').write_text(json.dumps(rows,indent=2)+'\n')
