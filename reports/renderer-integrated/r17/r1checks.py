"""Run the combined workspace unfiltered and the new bounded-guide error canary alone."""
from r1common import *
import subprocess as sp,re,tempfile,atexit
label,_,part=sys.argv[1:]
assert part in ("cargo","drain","cpu","cpuComplete","specialization","lazy","lazyCpu")
space()
start(label)
fc=part in ('specialization','lazy','lazyCpu')
cargo_dir=ram/('fcbuild' if fc else 'r1build')
tag='lazy' if part in ('lazy','lazyCpu') else 'speedFc' if fc else 'auxR1'
here=ram/tag/'src'
lazy_pick(tag)
assert not any(key.startswith(('NB_CORE_PACED','NB_RENDER_CORE','MTL_')) for key in os.environ)
assert (here/'Cargo.lock').exists() and shutil.disk_usage(ram).free>=1500*2**20
assert Path.cwd().parent.name=='.worktrees'
import secrets
tmp=Path.cwd().parent/('.'+secrets.token_hex(2))
tmp.mkdir(mode=0o700,exist_ok=False)
atexit.register(shutil.rmtree,tmp)
assert len(str(tmp)+'/nbd-unit-absent-99999/sock/ffffffffffffffff.sock')<104
env=dict(os.environ,CARGO_TARGET_DIR=str(cargo_dir),CARGO_PROFILE_RELEASE_LTO='false',CARGO_PROFILE_RELEASE_CODEGEN_UNITS='8',TMPDIR=str(tmp),RAYON_NUM_THREADS='4')
def bridge_child(pid,cargo):
    # The bridge gives its Blender daemon a new process group. Verify the
    # explicit test-only socket, its owner process, and the full parent chain.
    cmd=sp.check_output(['ps','-ww','-p',str(pid),'-o','ppid=,command='],text=True).split(None,1)
    if len(cmd)!=2 or not cmd[0].isdigit():return False
    parent=cmd[0]
    if not re.search(r'--socket /tmp/nb_bridge_test_'+parent+r'_\d+/test_daemon\.sock(?:\s|$)',cmd[1]):return False
    info=sp.check_output(['ps','-ww','-p',parent,'-o','ppid=,comm='],text=True).split(None,1)
    if len(info)!=2:return False
    if int(info[0])!=cargo or not info[1].startswith(str(cargo_dir/'release/deps/neoblender_bridge-')):return False
    l.log('verified bridge test child',pid,parent,cargo)
    return True
def cloned_daemon(pid,cargo):
    # The CLI isolation test launches a daemon in its own session. Accept only
    # the byte-identical copy in THIS ticket’s private directory and its live owner.
    exe=Path(sp.check_output(['ps','-ww','-p',str(pid),'-o','comm='],text=True).strip())
    if not exe.is_absolute() or exe.name!='neoblender-copy' or exe.is_symlink():return False
    m=re.fullmatch('nbd-builds-([0-9]+)',exe.parent.name)
    if not m or exe.resolve().parent.parent!=tmp.resolve():return False
    owner=m.group(1)
    if os.getsid(int(owner))!=cargo:return False
    parent=sp.check_output(['ps','-ww','-p',owner,'-o','ppid=,comm='],text=True).split(None,1)
    if len(parent)!=2 or int(parent[0])!=cargo or not parent[1].startswith(str(cargo_dir/'release/deps/daemon-')):return False
    if l.digest(exe)!=l.digest(cargo_dir/'release/neoblender'):return False
    l.log('verified CLI test executable',pid,owner,cargo)
    return True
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
                            # Test daemons call process_group(0), retaining our new POSIX session.
                            if os.getsid(int(pid))==sub.pid:
                                if exe=='Blender':
                                    parent=sp.check_output(['ps','-ww','-p',pid,'-o','ppid='],text=True).strip()
                                    l.log('owned nested Blender',pid,'ppid',parent,'session',sub.pid,'pgid',os.getpgid(int(pid)))
                                continue
                            if exe=='neoblender-copy' and cloned_daemon(pid,sub.pid):continue
                            if exe=='Blender' and bridge_child(pid,sub.pid):continue
                            if exe=='neoblender' and sp.check_output(['ps','-p',pid,'-o','comm='],text=True).strip()==str(cargo_dir/'release/neoblender'):continue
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
if fc and part!='lazyCpu':
    # Pipeline identity only. This test never renders a speaker, launches a film, or issues scene-specific work.
    single,status=test(part+'-cache',base+['-p','neoblender-render','--lib','core_metal_emitter_pipelines_do_not_leak_across_stills','--','--ignored','--test-threads=1'],220)
    assert status==0 and '1 passed; 0 failed' in single
    whole,status=test(part+'-workspace',base+['--workspace','--no-fail-fast','--','--test-threads=1'],225)
    assert 'bounded_guide_tiles_cover_every_lane_once ... ok' in whole
    raise SystemExit(status)
if part in ('cpu','lazyCpu'):
    cpu_name='lazyCpu' if part=='lazyCpu' else 'r1cpu'
    patch=r.parent/'r16/series/14-cpu.patch'
    assert l.digest(patch)=='3335f72d0c117e1a452a356d2eab30299d9987cfa1094072cb2aa3807eea5013'
    g=dict(os.environ,GIT_INDEX_FILE=str(ram/(cpu_name+'.index')))
    def git(*args):return sp.check_output(['git',*args],env=g)
    git('read-tree',l.head)
    git('apply','--cached',patch)
    compiled=git('write-tree').decode().strip()
    assert set(git('diff','--name-only',l.head,compiled).decode().splitlines())<={'crates/neoblender-render/src/pathtracer.rs','crates/neoblender-render/src/pathtracer/prepared.rs'}
    here=ram/cpu_name
    here.mkdir()
    sp.run(['tar','-x','-C',here],input=git('archive',compiled,'Cargo.toml','Cargo.lock','crates','bench','examples','profiles','interop','blender_bridge','neoblender_bridge','docs','README.md','README.zh-CN.md','llms.txt','SKILL.md','grammar'),check=True)
    l.write(dict(parent=l.head,tree=compiled,patch=l.digest(patch)),r/(cpu_name+'.json'))
if part=='cpuComplete':
    from hashlib import sha1
    info=l.read(r/'r1cpu.json')
    assert info['parent']==l.head
    here=ram/'r1cpu'
    for item in ('llms.txt','README.zh-CN.md'):
        content=sp.check_output(['git','show',info['tree']+':'+item])
        if not (here/item).exists():(here/item).write_bytes(content)
        assert (here/item).read_bytes()==content
    for pair in sp.check_output(['git','ls-tree','-r',info['tree'],'--','crates','llms.txt','README.md','README.zh-CN.md','SKILL.md','Cargo.toml','Cargo.lock']).decode().splitlines():
        metadata,item=pair.split('\t',1)
        blob=(here/item).read_bytes()
        assert sha1(b'blob '+str(len(blob)).encode()+b'\0'+blob).hexdigest()==metadata.split()[-1]
if part in ('cargo','cpu','cpuComplete','lazyCpu'):
    whole,status=test({'cargo':'clean-workspace','cpu':'cpu-workspace','cpuComplete':'cpu-complete','lazyCpu':'lazy-cpu-workspace'}[part],base+['--workspace','--no-fail-fast','--','--test-threads=1'],210)
    assert 'bounded_guide_tiles_cover_every_lane_once ... ok' in whole
    raise SystemExit(status)
tiny,res=test('drain',base+['-p','neoblender-render','--lib','core_metal_bounded_guide_drains_and_never_replays','--','--ignored','--test-threads=1'],100)
assert res==0 and '1 passed; 0 failed' in tiny
p,res=test('python',[sys.executable,'-B','-m','unittest','discover','-s','bench/integrated','-p','test_guide_validation.py'],25)
assert res==0
assert l.eligibility()
