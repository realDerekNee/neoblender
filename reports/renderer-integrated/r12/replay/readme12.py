"""Optional feasibility work using only leftover validation time and no candidate render."""
import sys,os,json,time,subprocess as sp,hashlib
from pathlib import Path
sys.path[:0]=['bench/integrated']
from nonscore12 import validation,api
from stills import BLENDER,digest
p=api.REPORT/'integrated/r12/readme-preflight'
src=api.WORK/'.scene-library/dl'
specs=json.loads((p/'sources.json').read_text())
def remaining():
    assert api.LOCK.read_text().strip()==os.environ['INTEGRATED_LOCK_OWNER']
    return min(api.LOCK.stat().st_mtime+int(sys.argv[1]),float(os.environ['INTEGRATED_STOP_AT'])-12)-time.time()
def test(key,mode):
    out=p/(key+'-'+mode)
    if out.with_suffix('.log').exists():return
    if remaining()<(14 if mode=='open' else 24):return
    t=time.time()
    print(time.ctime(),'Cycles feasibility',key,mode,round(remaining()),flush=True)
    case=specs[key]
    assert digest(src/case['source'])==case['sha256']
    # A separate cold Blender for each original scene. No disk outputs.
    env=dict(os.environ,CYCLES_METAL_SPECIALIZATION_LEVEL='0',CYCLES_METAL_DISABLE_BINARY_ARCHIVES='1',
             INTEGRATED_STOP_AT=str(int(t+min(remaining(),24 if mode=='open' else 72))))
    cmd=[BLENDER,'-b','--factory-startup','-Y','-t','3','--python-exit-code','2','-P',p/'open_cycles.py','--',key,mode]
    res=validation(cmd,env=env,capture_output=True,text=True)
    raw=res.stderr+'\n'+res.stdout
    out.with_suffix('.log').write_text(raw)
    if res.returncode:
        print('read only check failed',key,res.returncode,raw[-340:],flush=True)
        if any(s in raw for s in ['GPU Hang','MTLCommandBufferErrorDomain','kIOGPU','CPU fallback','Metal retry']):raise SystemExit(res.returncode)
        # Reject this scene. Only a fresh idle interval permits the next distinct scene.
        if res.returncode in (75,76):
            if 'Studio worker changed' not in raw or 'DISCARD' not in raw or remaining()<64:raise SystemExit(res.returncode)
            try:sp.run([sys.executable,'.integrate/precheck12.py'],check=True,timeout=min(18,remaining()-8))
            except (sp.CalledProcessError,sp.TimeoutExpired):raise SystemExit(res.returncode)
        return
    prefix='ASSET_OPEN ' if mode=='open' else 'ASSET_METAL '
    records=[json.loads(l.split(' ',1)[1]) for l in res.stdout.splitlines() if l.startswith(prefix)]
    assert len(records)==(1 if mode=='open' or key in ('spring','junk-shop') else 2)
    a=records[-1]
    assert a['source']==case and a['eligible']==False and a['owner']==os.environ['INTEGRATED_LOCK_OWNER']
    assert digest(src/case['source'])==case['sha256']
    a.update(elapsed_with_launch=time.time()-t,original_unchanged=True)
    out.with_suffix('.json').write_text(json.dumps(a,indent=2))
    print('asset completion',key,mode,a['open_s'],a.get('times',[]),flush=True)
for key in specs:test(key,'open')
for key in specs:
    if (p/(key+'-open.json')).is_file():test(key,'cost')
