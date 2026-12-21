"""Isolated tiled controls for diagnostic detail only. Production gates remain locked."""
from common20 import *
label,entry_task,mode,*args=sys.argv[1:]
assert entry_task=='tileproof20' and mode=='proof'
assert (w/'current').read_text().strip()==stages['candidate']
original=w/'src/bench/huge/project.py'
shim=r/'native_tiles20.py'
flags=dict(R20_CAMERA=str(original),R20_CAMERA_HASH=l.digest(original))
def evidence(p,config,folder):
    records=[json.loads(x[len('R20_NATIVE_TILE '):]) for x in p.stdout.splitlines() if x.startswith('R20_NATIVE_TILE ')]
    setup,=[json.loads(x[len('R20_NATIVE_LIMIT '):]) for x in p.stdout.splitlines() if x.startswith('R20_NATIVE_LIMIT ')]
    expected=[]
    for part in config['sweep'].split(','):
        spp,seed,it=map(int,part.split(':'))
        expected.extend([[phase,256,spp,seed] for phase in ('start','done')]*it)
    assert expected==records and setup['tile']==256
    l.write(dict(setup=setup,actual=records,shim=l.digest(shim),script=l.digest(original),owner=l.owner),folder/'native-tiles.json')
if mode=='proof':
    out=start(label)
    bind('candidate','instanced')
    src=out/'fixture.blend'
    setup="import bpy; s=bpy.context.scene; s.render.engine='CYCLES'; s.render.resolution_x=1920; s.render.resolution_y=1080; s.cycles.use_denoising=False; bpy.ops.wm.save_as_mainfile(filepath="+repr(str(src))+")"
    dest=out/'batch'
    cfg=dict(scene='fixture',blend=str(src),src=str(src),profile='scene',height=1080,backend='cycles',cycles_control=True,rigs=False,
             debug=False,compositor='project',dest=str(dest),sweep='2:233:1,2:9941:1')
    p=l.launch(dest,[l.blender,'-b','--factory-startup','-Y','-t',4,'--python-exit-code',2,'--python-expr',setup,
         '-P',v/'seed14.py','-P',shim,'--',json.dumps(cfg)],dict(flags,INTEGRATED_FOOTPRINT=1,CYCLES_METAL_SPECIALIZATION_LEVEL=0,CYCLES_METAL_DISABLE_BINARY_ARCHIVES=1))
    evidence(p,cfg,dest)
    data,=[json.loads(x[7:]) for x in p.stdout.splitlines() if x.startswith('RESULT ')]
    assert data['transport']['backend']=='GPU' and data['transport']['res']==[1920,1080] and len(data['rows'])==2
    for z in data['rows']:
        buf=dest/f"2-{z['seed']}.rgb"
        assert l.digest(buf)==z['rgb_sha256']
        retire(buf)
    l.write(data,out/'fixture.json')
    assert l.eligibility()
    raise SystemExit
