"""Export and check structure only. No timed draws, no Cycles images, no parameter edits."""
import os,sys,subprocess as sp,json,shutil,tempfile
from pathlib import Path
code=Path(__file__).resolve().parent
sys.path.insert(0,str(code.parent/'rc14'))
import lane13 as l
from project_mode14 import choose
sys.path.insert(0,'bench/integrated/compat')
import compat_math
out=l.o/'final2'
label=sys.argv[1]
d=l.o/'final/huge'/label
src=l.report.parent/'.scene-library/dl'/l.read(d/'input.json')['source']['source']
info,=[json.loads(r[15:]) for r in (d/'route/run.log').read_text().splitlines() if r.startswith('PROJECT_INPUTS ')]
mode=compat_math.choose(info,choose)
assert l.api.LOCK.read_text().strip()==str(os.getppid())
assert not l.api.workers.screen(l.tests_only(l.api.quiet.competing()))
print('STRUCTURE',label,mode,flush=True)
with tempfile.TemporaryDirectory(dir=code) as scratch:
    if mode=='instanced':
        if not (d/'capture/request.json').is_file():
            import sysconfig
            cfg=dict(scene=label,blend=str(src),height=1080,out=scratch,bulk_mesh=True,edits=None,seal=False,pillow=sysconfig.get_paths()['purelib'])
            req=dict(command=[l.blender,'-b','--factory-startup','-Y','-t','6','--python-exit-code','1','-P','bench/huge/instanced.py','--',json.dumps(cfg)],
                 flags=dict(NB_MATERIAL_NODES=1,NB_PACK_IMAGES=1,NB_LARGE_ATLAS=1,NB_CLAMP_INDIRECT=1,NB_PHYSICS_REFERENCE=0,INTEGRATED_FOOTPRINT='1'))
        else:
            req=l.read(d/'capture/request.json')
        cmd=req['command']
        cmd[-1]=json.dumps(dict(json.loads(cmd[-1]),out=scratch))
        i=cmd.index('-P')
        cmd[i:i]=['-P','bench/integrated/compat/instance_entry.py']
        env=req['flags']
        target='native.json'
    else:
        cfg=dict(out=scratch,name=label,height=1080,runs=3,chunks=1,ref=False,seed=17431,part=0,parts=1,spp=0,tag='capture_scene')
        cmd=[l.blender,'-b','--factory-startup','-Y','--disable-depsgraph-on-file-load','-t','5',str(src),'--python-exit-code','2','-P','bench/production/capture.py','--',json.dumps(cfg)]
        env=dict(NB_MATERIAL_NODES=1,NB_PACK_IMAGES=1,NB_LARGE_ATLAS=1,NB_CLAMP_INDIRECT=1,NB_PHYSICS_REFERENCE=0,INTEGRATED_FOOTPRINT='1')
        target='scene.json'
    env["NB_BENCH_LAUNCH_NS"]=__import__("time").time_ns()
    sp.run(cmd,env=dict(os.environ,**{k:str(v) for k,v in env.items()}),timeout=240,check=True)
    obj=l.read(Path(scratch)/target)
    print('STRUCTURE_OK',label,mode,len(obj['materials']),flush=True)
    if mode=='instanced':
        print('PROGRAMS',[(m.get('name'),m['node_graph']['limits']) for m in obj['materials'] if m['node_graph']['limits']][:8],flush=True)
