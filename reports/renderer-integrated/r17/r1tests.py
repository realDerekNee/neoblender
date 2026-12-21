"""Run the combined workspace unfiltered and the new bounded-guide error canary alone."""
from r1common import *
import subprocess as sp,re
label,_,=sys.argv[1:]
raise SystemExit('Archived. Long socket path. Use the short-directory QA client.')
space()
start(label)
here=ram/'auxR1/src'
pick('auxR1')
assert not any(key.startswith(('NB_CORE_PACED','NB_RENDER_CORE','MTL_')) for key in os.environ)
assert (here/'Cargo.lock').exists() and shutil.disk_usage(ram).free>=1500*2**20
env=dict(os.environ,CARGO_TARGET_DIR=str(ram/'r1build'),CARGO_PROFILE_RELEASE_LTO='false',CARGO_PROFILE_RELEASE_CODEGEN_UNITS='8',TMPDIR=str(ram),RAYON_NUM_THREADS='4')
def test(label,cmd,sec):
    path=r/'qa'/('r1-'+label+'.log')
    assert l.timeleft()>sec+4 and not path.exists()
    assert l.eligibility() and l.timeleft()>sec
    l.log('begin',label,cmd)
    with path.open('x') as f:
        sub=sp.Popen(cmd,stdout=f,stderr=sp.STDOUT,cwd=here,env=env,start_new_session=True)
        try:rc=sub.wait(timeout=min(l.timeleft()-2,sec))
        except sp.TimeoutExpired:
            l.api.quiet.stop_child(sub,group=True)
            raise SystemExit(74)
    text=path.read_text(errors='replace')
    assert l.timeleft()>0
    if re.search(r'GPU Hang|Metal command buffer error|kIOGPU|MTLCommandBufferError|CPU fallback|Metal retry',text,re.I):raise SystemExit(76)
    if rc==0:path.with_suffix('.ok').touch()
    l.log(label,'rc',rc,'sha256',l.digest(path))
    return text,rc
base=['cargo','test','--release','--locked','--offline','--features','neoblender-render/huge-scenes,neoblender-render/bench-linear','-j3']
whole,status=test('workspace',base+['--workspace','--no-fail-fast','--','--test-threads=1'],210)
assert 'bounded_guide_tiles_cover_every_lane_once ... ok' in whole
tiny,res=test('drain',base+['-p','neoblender-render','--lib','core_metal_bounded_guide_drains_and_never_replays','--','--ignored','--test-threads=1'],100)
assert res==0 and '1 passed; 0 failed' in tiny
p,res=test('python',[sys.executable,'-B','-m','unittest','discover','-s','bench/integrated','-p','test_guide_validation.py'],25)
assert res==0
assert l.eligibility()
raise SystemExit(status)
