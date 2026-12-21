"""Diagnostic pre/post pairs. Raw capture changes frame cost. No timing may be published."""
from common20 import *
label,entry,key,stage,*seeds=sys.argv[1:]
assert entry=='raw20' and stage=='rawA' and seeds==['17431','7927'] and key in ('perfume_glass','monster','classroom')
path=r/('uniform20.py' if key=='perfume_glass' else 'duo20.py')
script=path.read_text()
def rep(a,b):
    global script
    assert script.count(a)==1,a
    script=script.replace(a,b)
if key=='perfume_glass':
    rep("stage=='candidate'","stage=='rawA'")
else:
    # Use the same executable, camera and flags for both measurements, except density.
    script=script.replace("'candidate'","'rawA'").replace("'density'","'rawD'")
    rep("l.write(checks,out/f'quality-{num}{suffix}.json')","l.write(checks,out/f'quality-{num}.json')")
    if key=='classroom':
        # The original Cycles job at 7927 is quarantined. Apply the proof-tested tile cap.
        spec=(r/'protected20.py').read_text()
        exec(spec[spec.index('original=w/'):spec.index("if args[0]=='spring':")])
        guard_flags=flags
        rep("cmd=args+['-P',tree/'bench/huge'/script,'--',json.dumps(config)]",
            """cmd=args+['-P',shim if script=='project.py' else tree/'bench/huge'/script,'--',json.dumps(config)]
    if script=='project.py':flags.update(guard_flags)""")
        rep("    p=l.launch(folder,cmd,flags)",'    p=l.launch(folder,cmd,flags)\n    if script=="project.py":evidence(p,config,folder)')
rep("if task.startswith('post'):","""if task.startswith('post'):
        flags['NB_CAMERA_CHECK']=str(folder)""")
rep("    l.write(checks,out/f'quality-{num}.json')","""    assert len(layers)==1
    saved=dict(owner=l.owner,scene=key,source=entry['sha256'],seed=seed,tree=l.head,ref=ref['target'],diagnostic=True)
    for phase in ('prior','sent'):
        f=out/ntag/(phase+'.f32')
        hsh=l.digest(f)
        data=pixels(f,hsh)
        assert np.isfinite(data).all() and data.shape==target.shape
        loc={}
        if key=='perfume_glass':
            for k,(x,y,u,v) in dict(inside=(619,393,678,462),edge=(710,304,775,475),reflection=(495,525,785,720)).items():
                loc[k]=eq.score(data[y:v,x:u],target[y:v,x:u])
        saved[phase]=dict(digest=hsh,score=eq.score(data,target),rois=loc)
        retire(f)
    l.write(saved,out/f'raw-{num}.json')
    checks['diagnostic']=True
    l.write(checks,out/f'quality-{num}.json')""")
if key!='perfume_glass':
    script=script.replace("l.write(checks,out/f'quality-{num}.json')","l.write(checks,out/f'quality-{num}{suffix}.json')").replace("out/f'raw-{num}.json'","out/f'raw-{num}{suffix}.json'").replace("tree=l.head,ref=ref['target']","tree=l.head,ref=ref['target']")
exec(compile(script,str(path),'exec'),dict(globals(),__name__='__main__',__file__=str(path)))
