"""Export, trace and composite factory primitives. Drop all temporary pixels and timing."""
import os,sys,json,sysconfig,subprocess as sp,tempfile
from pathlib import Path
import numpy as np
import lane13 as l
assert l.api.LOCK.read_text().strip()==str(os.getppid())
assert not l.api.workers.screen(l.tests_only(l.api.quiet.competing()))
env=dict(os.environ,NB_MATERIAL_NODES='1',NB_PACK_IMAGES='1',NB_LARGE_ATLAS='1',
         NB_PHYSICS_REFERENCE='0',NB_BENCH_STOP_ON_RESET='1',NB_CLAMP_INDIRECT='1')
base=[l.blender,'-b','--factory-startup','-Y','-t','6','--python-exit-code','1']
p=Path(__file__).resolve().parent

def job(args):
    r=sp.run(args,env=env,stdout=sp.PIPE,stderr=sp.STDOUT,text=True,timeout=100)
    for line in r.stdout.splitlines():
        if not line.startswith('RESULT '): print(line[:300],flush=True)
    r.check_returncode()
    assert not any(s in r.stdout for s in ['kIOGPU','Metal retry','GPU Hang','MTLCommandBufferError','CPU fallback'])
    return [json.loads(row[7:]) for row in r.stdout.splitlines() if row.startswith('RESULT ')]

with tempfile.TemporaryDirectory(dir=p) as scratch:
    d=Path(scratch)
    src=d/'input.blend'
    job([*base,'-P',p/'make_synthetic.py','--',src])
    cfg=dict(scene='fixture',blend=str(src),height=180,out=str(d))
    res,=job([*base,'-P','bench/integrated/compat/instance_entry.py','-P','bench/huge/instanced.py','--',json.dumps(dict(cfg,bulk_mesh=True,edits=None,seal=False,pillow=sysconfig.get_paths()['purelib']))])
    assert l.read(d/'native.json')['stats']==res['stats']
    assert len(l.read(d/'native.json')['materials'])==4
    print('SYNTHETIC_INSTANCE_OK',flush=True)
    n,=job([l.binary.parent/'instanced',d,'12','17431','3','trial'])
    assert n['metal_rt'] and 'Apple M4 Pro' in n['device'] and n['spp']==12 and n['seed']==17431
    for i in range(3):
        (d/f'trial-{i}.film').replace(d/f'{i}.film')
    print('SYNTHETIC_METAL_OK',flush=True)
    post,=job([*base,'-P','bench/integrated/compat/compositor_entry.py','-P','bench/huge/composite.py','--',json.dumps(dict(cfg,source=str(d),width=320,compositor='project',count=3,spp=12,auto_threads=False))])
    value=np.fromfile(d/'2.rgb',dtype='<f4')
    assert len(post['rows'])==3 and value.size==180*320*3 and np.isfinite(value).all() and value.max()>0
    print('SYNTHETIC_POST_OK',flush=True)
