"""Run the combined workspace unfiltered and the new bounded-guide error canary alone."""
from r1common import *
import subprocess as sp,re,tempfile,atexit
label,_,part=sys.argv[1:]
assert part in ("cargo","drain","cpu")
space()
start(label)
here=ram/'auxR1/src'
pick('auxR1')
assert not any(key.startswith(('NB_CORE_PACED','NB_RENDER_CORE','MTL_')) for key in os.environ)
assert (here/'Cargo.lock').exists() and shutil.disk_usage(ram).free>=1500*2**20
assert Path.cwd().parent.name=='.worktrees'
import secrets
tmp=Path.cwd().parent/('.'+secrets.token_hex(2))
tmp.mkdir(mode=0o700,exist_ok=False)
atexit.register(shutil.rmtree,tmp)
assert len(str(tmp)+'/nbd-unit-absent-99999/sock/ffffffffffffffff.sock')<104
env=dict(os.environ,CARGO_TARGET_DIR=str(ram/'r1build'),CARGO_PROFILE_RELEASE_LTO='false',CARGO_PROFILE_RELEASE_CODEGEN_UNITS='8',TMPDIR=str(tmp),RAYON_NUM_THREADS='4')
def test(label,cmd,sec):
    path=r/'qa'/('r1-'+label+'.log')
    assert l.timeleft()>sec+4 and not path.exists()
    assert l.eligibility() and l.timeleft()>sec
    l.log('begin',label,cmd)
    with path.open('x') as f:
        sub=sp.Popen(cmd,stdout=f,stderr=sp.STDOUT,cwd=here,env=env,start_new_session=True)
        deadline=time.monotonic()+sec
        try:
            while True:
                try:
                    rc=sub.wait(timeout=1)
                    break
                except sp.TimeoutExpired:
                    space(705)
                    if l.timeleft()<4 or time.monotonic()>deadline:raise SystemExit(74)
                    other=[]
                    for pid,exe in l.api.quiet.competing(sub):
                        try:
                            if os.getpgid(int(pid))==sub.pid:continue
                            if exe=='neoblender' and sp.check_output(['ps','-p',pid,'-o','comm='],text=True).strip()==str(ram/'r1build/release/neoblender'):continue
                        except (ProcessLookupError,sp.CalledProcessError):continue
                        other.append((pid,exe))
                    hazard=l.api.workers.screen(other,running=True)
                    if hazard:
                        l.log('competing',hazard)
                        raise SystemExit(75)
        except BaseException:
            l.api.quiet.stop_child(sub,group=True)
            raise
    text=path.read_text(errors='replace')
    assert l.timeleft()>0
    if re.search(r'GPU Hang|Metal command buffer error|kIOGPU|MTLCommandBufferError|CPU fallback|Metal retry',text,re.I):raise SystemExit(76)
    if rc==0:path.with_suffix('.ok').touch()
    l.log(label,'rc',rc,'sha256',l.digest(path))
    return text,rc
base=['cargo','test','--release','--locked','--offline','--features','neoblender-render/huge-scenes,neoblender-render/bench-linear','-j3']
if part=='cpu':
    patch=r.parent/'r16/series/14-cpu.patch'
    assert l.digest(patch)=='3335f72d0c117e1a452a356d2eab30299d9987cfa1094072cb2aa3807eea5013'
    g=dict(os.environ,GIT_INDEX_FILE=str(ram/'cpuR1.index'))
    def git(*args):return sp.check_output(['git',*args],env=g)
    git('read-tree',l.head)
    git('apply','--cached',patch)
    compiled=git('write-tree').decode().strip()
    assert set(git('diff','--name-only',l.head,compiled).decode().splitlines())<={'crates/neoblender-render/src/pathtracer.rs','crates/neoblender-render/src/pathtracer/prepared.rs'}
    here=ram/'r1cpu'
    here.mkdir()
    sp.run(['tar','-x','-C',here],input=git('archive',compiled,'Cargo.toml','Cargo.lock','crates','bench','examples','profiles','interop','blender_bridge','neoblender_bridge','docs','README.md','SKILL.md','grammar'),check=True)
    l.write(dict(parent=l.head,tree=compiled,patch=l.digest(patch)),r/'r1cpu.json')
if part in ('cargo','cpu'):
    whole,status=test('short-workspace' if part=='cargo' else 'cpu-workspace',base+['--workspace','--no-fail-fast','--','--test-threads=1'],210)
    assert 'bounded_guide_tiles_cover_every_lane_once ... ok' in whole
    raise SystemExit(status)
tiny,res=test('drain',base+['-p','neoblender-render','--lib','core_metal_bounded_guide_drains_and_never_replays','--','--ignored','--test-threads=1'],100)
assert res==0 and '1 passed; 0 failed' in tiny
p,res=test('python',[sys.executable,'-B','-m','unittest','discover','-s','bench/integrated','-p','test_guide_validation.py'],25)
assert res==0
assert l.eligibility()
