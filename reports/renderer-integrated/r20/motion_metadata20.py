"""Metadata only. Re-export the frozen motion scene and read all dependency graph poses. Never render."""
from common20 import *
from film_metrics14 import frames,sample
import numpy as np
from PIL import Image
label,_,=sys.argv[1:]
out=start(label)
pre=[l.blender,'-b','--factory-startup','-Y']
bind('sensor','neoblender')
source=l.read(l.o/'v13/source.json')
assert all(l.digest(f)==sha for f,sha in source['inputs'].items())
assert label=='poseOnly'
for job in (v/'film13/export.py',r/'pose_scene20.py'):
    assert 'bpy.ops.render' not in job.read_text()
assert all(not l.read(r/f'evidence/{tag}/manifest.json')['rc'] for tag in ('testVis','tileProof'))
src=out/'v13';src.mkdir()
home=out/'film';home.mkdir()
l.write(dict(source,head=l.head,source_run=source['head']),src/'source.json')
shutil.copyfile(l.o/'v13/film.nb',src/'film.nb')
assert l.digest(src/'film.nb')==l.digest(l.report/'round1/film2/film36.nb')
l.launch(out/'export',[*pre,'-t',4,'--python-exit-code',2,'-P',v/'film13/export.py','--',src])
saved=l.from_file(src,'film')
assert l.digest(src/'film.blend')==saved['sha256']
assert saved['sample_clamp_indirect']==30 and saved['blur_glossy']==1
first,stop=49,53
n=stop-first
assert n==4 and shutil.disk_usage(out).free>10*2**30
shape=(1080,1920,3)
md={}
bind('sensor','neoblender')
l.launch(out/'motion', [*pre,src/'film.blend','-t',4,'--python-exit-code',2,'-P',r/'pose_scene20.py','--',out/'poses-blender.json'])
pose=l.read(out/'poses-blender.json')
assert len(pose['poses'])==181 and len(pose['visibility'])==5
for k in ('sensor','visibleSerial'):
    b=l.read(r/f'poses-{k}.json')
    assert b['tree']==stages[k] and b['cli']==l.digest(bind(k,'neoblender'))
    assert b['checker']==l.digest(r/'pose20.rs') and b['ir']==l.digest(v/'film13/scene.json')
l.write(dict(owner=l.owner,rendered=False,source=l.digest(src/'film.nb'),ir=l.digest(v/'film13/scene.json'),exporter=l.digest(v/'film13/export.py'),observer=l.digest(r/'pose_scene20.py'),frames=len(pose['poses'])),out/'inspection.json')
assert l.eligibility()
