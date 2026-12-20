"""Non-scoring tests. Default Rust suite unfiltered, explicit safe opt-ins in separate processes."""
import sys,os,time,signal,subprocess as sp,json
from pathlib import Path
sys.path[:0]=['bench/integrated','bench/core']
from locked import LOCK,REPORT,ROOT
import quiet
from studio_idle import Monitor
from check_only12 import tests_only
o=REPORT/'integrated/r12/post-r8'
py=sys.executable
mode=sys.argv[1] if len(sys.argv)>1 else 'full'
end=544 if mode=='full' else int(mode)
owner=os.environ['INTEGRATED_LOCK_OWNER']
monitor=Monitor()
handle=LOCK.open('rb')
def left():
    assert LOCK.read_text().strip()==owner and os.path.samestat(os.fstat(handle.fileno()),LOCK.stat())
    return min(LOCK.stat().st_mtime+end,float(os.environ['INTEGRATED_STOP_AT'])-7)-time.time()
def safe():
    for _ in range(12):
        if left()<4:raise SystemExit(0)
        others=monitor.screen(tests_only(quiet.competing()))
        if not others:return
        time.sleep(0.9)
    raise SystemExit(75)
env=dict(os.environ,CARGO_PROFILE_RELEASE_LTO='false',CARGO_PROFILE_RELEASE_CODEGEN_UNITS='8',RAYON_NUM_THREADS='4',NEOBLENDER_DAEMON='0')
def test(key,cmd,budget,**flags):
    f=o/(key+'.log')
    if f.exists() or left()<budget:return
    safe()
    if left()<budget:return
    print(time.ctime(),'verify',key,int(left()),flush=True)
    with f.open('x') as log:
        job=sp.Popen(cmd,env=dict(env,**flags),stdout=log,stderr=sp.STDOUT,start_new_session=True)
        try:
            job.wait(timeout=min(left(),max(45,budget*2)))
        except sp.TimeoutExpired:
            quiet.stop_child(job,group=True)
            print('TEST_TIMEOUT',file=log)
            raise SystemExit(76)
    print(time.ctime(),key,job.returncode,flush=True)
    raw=f.read_text(errors='replace')
    if 'kIOGPU' in raw or 'GPU Hang' in raw or job.returncode==76:raise SystemExit(76)
    if job.returncode==0:f.with_suffix('.ok').touch()
    safe()


# Keep the two R7 opt-ins on the archived test binaries, away from all R8 results.
sp.run(['shasum','-a256','-c',o.parent/'r7-archived.sha256'],check=True)
archive=ROOT/'target/qa12-locked'
r7=next(archive.glob('neoblender_render-*'))
wasm=next(archive.glob('neoblender_wasm-*'))
glb=(ROOT/'bench/results/round1/fair_tmp/02_studio_product_turntable_hb.glb').resolve(strict=True)
assert glb.stat().st_size > 65536
test('../wasm-timing',[wasm,'progressive_timing::prepare_time_of_a_real_scene','--exact','--ignored','--nocapture'],9,NB_TIME_GLB=str(glb))
test('../core-animation',[r7,'tests::core_animation_audit','--exact','--ignored','--nocapture','--test-threads=1'],31,NB_RENDER_CORE='1')
test('workspace',['cargo','test','--release','--workspace','--offline','--no-fail-fast','-j3','--','--test-threads=1'],73)
