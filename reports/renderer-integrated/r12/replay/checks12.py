"""One validation lease. Never invoke a formal render or publish a scene time."""
from pathlib import Path
import sys,os,time,subprocess as sp,re
sys.path.insert(0,'bench/integrated')
from locked import LOCK,ROOT,REPORT
import pidwatch12
o=REPORT/'integrated/r12'
owner=os.environ['INTEGRATED_LOCK_OWNER']
py=sys.executable
stamp=LOCK.stat().st_mtime
env=dict(os.environ,R12_UNSCORED='1')
def left():
    assert LOCK.read_text().strip()==owner
    return min(stamp+549,float(os.environ['INTEGRATED_STOP_AT'])-8)-time.time()
def run(n,*args):
    if left()<n:
        print(time.ctime(),'insufficient remaining budget',args);return False
    print(time.ctime(),int(left()),'quality/diagnostic only',args,flush=True)
    rc=sp.run([py,*args],env=env).returncode
    if rc==0:return True
    print(time.ctime(),'failed validation',args,rc,flush=True)
    # On reset, fault or fallback, end the ticket. Never repeat the affected job.
    for f in o.rglob('*.log'):
        if not f.is_file() or f.stat().st_mtime<stamp or f.name.startswith('batch-'):continue
        log=f.read_text(errors='replace')
        if re.search(r'GPU Hang|kIOGPU|IOGPUCommandBufferCallbackError|MTLCommandBufferErrorDomain|Metal command buffer error|Metal retry|CPU fallback|GPU path tracer unavailable|DISCARD lost or expired',log,re.I):
            print('device failure, close validation ticket',f);raise SystemExit(76)
    if left()>84:
        sp.run([py,'.integrate/precheck12.py'],env=env,check=True)
    return False
if not (o/'physics/metal-reference.csv').exists() or not (o/'post-r7/metal-physics-needle.csv').exists():
    run(80,'.integrate/gates12.py','480')
if not (o/'hops/perfume.log').exists():run(54,'.integrate/runhops12.py','speed')
if len(list((o/'motion').glob('*/receipt.json')))<7:run(109,'.integrate/motion12.py')
if list((o/'motion').glob('*/receipt.json')):run(8,'.integrate/score-motion12.py')
if not (o/'hops/monster.log').exists() and left()>202:
    if (ROOT/'target/production/monster/int12/capture_scene.json').is_file() or run(58,'.integrate/real12.py','monster'):
        run(173,'.integrate/runhops12.py','hops')
if left()>88:run(78,'.integrate/qa12.py',str(min(540,round(time.time()-stamp)+175)))
if left()>88:run(65,'.integrate/readme12.py','374')
print(time.ctime(),int(left()),'end unscored checks',flush=True)
