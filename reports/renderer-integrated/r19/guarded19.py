"""Isolated tiled controls for diagnostic detail only. Production gates remain locked."""
from common19 import *
label,entry_task,mode,*args=sys.argv[1:]
assert entry_task=='guarded19' and mode in ('proof','truth','pair')
assert (w/'current').read_text().strip()==stages['candidate']
original=w/'src/bench/huge/project.py'
shim=r/'native_tiles19.py'
flags=dict(R19_CAMERA=str(original),R19_CAMERA_HASH=l.digest(original))
def evidence(p,config,folder):
    records=[json.loads(x[len('R19_NATIVE_TILE '):]) for x in p.stdout.splitlines() if x.startswith('R19_NATIVE_TILE ')]
    setup,=[json.loads(x[len('R19_NATIVE_LIMIT '):]) for x in p.stdout.splitlines() if x.startswith('R19_NATIVE_LIMIT ')]
    expected=[]
    for part in config['sweep'].split(','):
        spp,seed,it=map(int,part.split(':'))
        expected.extend([[phase,384,spp,seed] for phase in ('start','done')]*it)
    assert expected==records and setup['tile']==384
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
proof,args=args[0],args[1:]
proof_base=r/'evidence'/proof
assert not l.read(proof_base/'manifest.json')['rc']
limits=l.read(proof_base/'batch/native-tiles.json')
assert limits['shim']==l.digest(shim) and limits['script']==l.digest(original) and len(limits['actual'])==4
assert args==['scanlands','candidate']+(['17431','7927'] if mode=='pair' else [])
base=r/('ref19.py' if mode=='truth' else 'run19.py')
body=base.read_text()
def replace(before,after):
    global body
    assert body.count(before)==1,before
    body=body.replace(before,after)
replace("cmd=args+['-P',tree/'bench/huge'/script,'--',json.dumps(config)]",
        """cmd=args+['-P',shim if script=='project.py' else tree/'bench/huge'/script,'--',json.dumps(config)]
    if script=='project.py':flags.update(guard_flags)""")
replace('    p=l.launch(folder,cmd,flags)','    p=l.launch(folder,cmd,flags)\n    if script=="project.py":evidence(p,config,folder)')
if mode=='truth':
    replace("assert stage in ('s73','s2a','s79')","assert stage=='candidate' and key=='scanlands' and not seeds")
else:
    # Only launch if this specific limited native reference and the dynamic row scheduler are present.
    receipt=l.read(w/'tmp/ref-scanlands/receipt.json')
    data=r/'evidence'/receipt['label']
    assert receipt['tree']==stages['candidate'] and l.read(data/'manifest.json')['rc']==0
    former=l.read(data/'ref/native-tiles.json')
    assert all(former[k]==limits[k] for k in ('script','shim')) and former['setup']['tile']==384
    dispatch=(w/'src/crates/neoblender-render/src/huge/instanced.rs').read_text()
    assert 'bands::TARGET_MS' in dispatch and 'rows_per_band' in dispatch
    replace("assert key!='scanlands'","assert key=='scanlands' and stage=='candidate' and seeds==['17431','7927']")
    replace("                audit_dispatch(trace)","                audit_dispatch(trace)\n                assert trace['wave_target_ms']==48 and trace['wave_rows']")
sys.argv=[str(base),label,entry_task,*args]
exec(compile(body,str(base),'exec'),dict(__name__='__main__',__file__=str(base),shim=shim,evidence=evidence,guard_flags=flags))
