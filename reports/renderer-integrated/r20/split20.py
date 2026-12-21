"""Range accounting for untimed references only. The timed benchmark entry is unchanged."""
from common20 import *
import numpy as np
from seed14 import verify
label,task,mode,*args=sys.argv[1:]
assert task=='split20' and mode in ('proof','truth')
assert (w/'current').read_text().strip()==stages['progress']
assert (label,mode) in [('scanFixture','proof'),('scanRefTiles','truth')]
assert args==([] if mode=='proof' else ['scanlands','progress'])
code=(r/'protected20.py').read_text()
exec(code[code.index('original=w/'):code.index("if args[0]=='spring':")])
baseline=shim
sha=l.digest(baseline)
native_evidence=evidence
script=r/'ref_slices20.py'
def inspect(p,job,folder):
    native_evidence(p,job,folder)
    rows=[json.loads(x[len('R20_UNTIMED '):]) for x in p.stdout.splitlines() if x.startswith('R20_UNTIMED ')]
    plan=[]
    for span in job['sweep'].split(','):
        cap,seed,count=map(int,span.split(':'))
        assert count*16==cap
        plan.extend([[cap,seed,start,16] for start in range(0,cap,16)])
    assert [e[:4] for e in rows]==plan and len(set(z[4] for z in rows))==len(rows)
    assert all(0<x[6]<=25000 and np.isfinite(x[5]) and x[5]>0 for x in rows)
    l.write(dict(owner=l.owner,untimed=True,script=l.digest(script),native=l.digest(baseline),ranges=rows),folder/'subsets.json')
flags.update(R20_NATIVE_SHA=sha,INTEGRATED_FOOTPRINT=1,CYCLES_METAL_SPECIALIZATION_LEVEL=0,CYCLES_METAL_DISABLE_BINARY_ARCHIVES=1)
if mode=='proof':
    out=start(label)
    bind('progress','instanced')
    src=out/'fixture.blend'
    setup="import bpy; s=bpy.context.scene; s.render.engine='CYCLES'; s.render.resolution_x=1920; s.render.resolution_y=1080; s.cycles.use_denoising=False; bpy.ops.wm.save_as_mainfile(filepath="+repr(str(src))+")"
    frames=[];controls=[]
    for k,sub in enumerate((baseline,script)):
        dest=out/('split' if k else 'whole')
        cfg=dict(scene='fixture',blend=str(src),src=str(src),profile='scene',height=1080,backend='cycles',cycles_control=True,rigs=False,
             debug=False,compositor='project',dest=str(dest),sweep='32:233:2' if k else '32:233:1')
        cmd=[l.blender,'-b','--factory-startup','-Y','-t',4,'--python-exit-code',2]
        if not k:cmd+=['--python-expr',setup]
        p=l.launch(dest,[*cmd,'-P',v/'seed14.py','-P',sub,'--',json.dumps(cfg)],flags)
        (inspect if k else native_evidence)(p,cfg,dest)
        data,=[json.loads(x[7:]) for x in p.stdout.splitlines() if x.startswith('RESULT ')]
        verify([json.loads(x.partition(' ')[2]) for x in p.stdout.splitlines() if x.startswith('INTEGRATED_SEED_END ')],cfg,data['transport'])
        assert data['transport']['backend']=='GPU' and data['transport']['res']==[1920,1080]
        controls.append(data['transport'])
        z,=data['rows']
        buf=dest/'32-233.rgb'
        assert l.digest(buf)==z['rgb_sha256']
        frames.append(np.fromfile(buf,'<f4').astype('f8'))
        retire(buf)
        l.write(data,dest/'result.json')
    a,b=frames
    assert controls[0]==controls[1] and a.size==b.size==1920*1080*3
    error=float(np.sqrt(np.mean((a-b)**2)/np.mean(a*a)))
    l.write(dict(relative_error=error,peak=float(abs(a-b).max()),native=sha,script=l.digest(script)),out/'proof.json')
    assert error<=1e-5 and l.eligibility(),error
else:
    fixture=r/'evidence/scanFixture'
    proof=l.read(fixture/'proof.json')
    assert not l.read(fixture/'manifest.json')['rc'] and proof['relative_error']<=1e-5
    assert proof['script']==l.digest(script) and proof['native']==sha
    base=r/'ref20.py'
    body=base.read_text()
    def rep(a,b):
        global body
        assert body.count(a)==1
        body=body.replace(a,b)
    rep("cmd=args+['-P',tree/'bench/huge'/script,'--',json.dumps(config)]",
        """cmd=args+['-P',limit if script=='project.py' else tree/'bench/huge'/script,'--',json.dumps(config)]
    if script=='project.py':flags.update(guard_flags)""")
    rep('    p=l.launch(folder,cmd,flags)','    p=l.launch(folder,cmd,flags)\n    if script=="project.py":evidence(p,config,folder)')
    rep('256:233:1,256:9941:1','256:233:16,256:9941:16')
    sys.argv=[str(base),label,task,*args]
    exec(compile(body,str(base),'exec'),dict(__name__='__main__',__file__=str(base),limit=script,evidence=inspect,guard_flags=flags,verified_native=256))
