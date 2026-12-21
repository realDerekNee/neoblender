"""Unfiltered workspace test in the isolated CPU fix tree. Never used for a speed claim."""
from pathlib import Path
import sys,subprocess as sp,os,time,re,shutil
sys.path.insert(0,'.integrate/rr15')
import delivery13 as a,lane13 as l
root=Path(__file__).resolve().parent
a.checked_now()
a.verify()
assert root==a.MARK/'qa-crop'
assert l.api.LOCK.read_text().strip()==l.owner
l.budget=240
def check():
    sp.run(['shasum','-a256','--quiet','-c',root/'qa.sha256'],check=True)
check()
if not l.eligibility(): raise SystemExit(75)
lease=dict(scene='qa-crop',head=l.head,owner=l.owner,exclusive=True,limit=l.budget)
l.write(lease,root/'lease-qa-crop.json')
base=Path('.integrate/rr15').resolve()
cmd=[shutil.which('cargo'),'test','--release','--workspace','--features','neoblender-render/huge-scenes,neoblender-render/bench-linear','--locked','--offline','--no-fail-fast','-j3','--','--test-threads=1']
env={k:v for k,v in os.environ.items() if not k.startswith(('NB_','HB_','BENCH_','DENOISE','CYCLES_','PHYS_'))}
env.update(NB_BENCH_STOP_ON_RESET='1',NEOBLENDER_DAEMON='0',RAYON_NUM_THREADS='4',CARGO_PROFILE_RELEASE_LTO='false',CARGO_PROFILE_RELEASE_CODEGEN_UNITS='8',CARGO_TARGET_DIR=str(base/'motion-r1/target'))
log=root/'workspace.log'
l.write(dict(**lease,cmd=cmd,cwd=str(base/'qa-crop'),patch=l.digest(root.parent/'window/intrinsic-energy.patch')),root/'request.json')
def owned(pid,ppids):
    for _ in range(64):
        if pid==str(job.pid):return True
        if pid not in ppids:return False
        pid=ppids[pid]
    return False
with l.api.LOCK.open('r') as lock,log.open('x') as f:
    job=sp.Popen(cmd,cwd=base/'qa-crop',env=env,stdout=f,stderr=sp.STDOUT,start_new_session=True)
    try:
        while job.poll() is None:
            if l.timeleft()<8 or not os.path.samestat(os.fstat(lock.fileno()),l.api.LOCK.stat()):
                raise SystemExit(74)
            procs=sp.check_output(['ps','-ax','-o','pid=,ppid='],text=True)
            ppids=dict(row.split() for row in procs.splitlines())
            busy=l.api.workers.screen([(pid,name) for pid,name in l.api.quiet.competing(job) if not owned(pid,ppids)],running=True)
            if busy:print('EXCLUDED',busy);raise SystemExit(75)
            time.sleep(1)
    finally:
        if job.poll() is None:l.api.quiet.stop_child(job,group=True)
if job.returncode:raise SystemExit(job.returncode)
check()
text=log.read_text()
if re.search('GPU Hang|Metal command buffer error|kIOGPU|MTLCommandBufferError|GPU timeout|retrying on Metal|CPU fallback',text,re.I):raise SystemExit(76)
assert 'tests::gpu_matches_cpu_in_a_window ... ok' in text
assert not re.search('test result: FAILED',text)
assert l.timeleft()>1
l.write(dict(**lease,log=l.digest(log),manifest=l.digest(root/'qa.sha256')),root/'receipt.json')
print('Workspace test passed in isolated CPU fix tree')
