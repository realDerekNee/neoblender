from common21 import *
import subprocess as sp,re,tempfile,atexit
label,_,tag,part=sys.argv[1:]
assert part in ('cargo','drain','python','supplement','exact')
top=start(label)
(top/'qa').mkdir()
cargo_dir=w/'cargo'
here=w/'src'
assert (w/'current').read_text().strip()==stages[tag]
bind(tag,'gpu_bench')
ram=w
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
    path=top/'qa'/(label+'.log')
    assert l.timeleft()>sec+4 and not path.exists()
    assert l.timeleft()>sec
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
                    assert shutil.disk_usage(w).free > 4*2**30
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

if part=='exact':
    assert tag in ('candidate','oldExact') and os.environ['NB_STILL_EXACT_GUIDES']==os.environ['HB_STILL_EXACT_GUIDES']=='0'
    # The unit test injects retain=true/false locally. Neither invocation is a pairing against Cycles.
    text,rc=test('guide-proof',base+['-p','neoblender-render','--lib','exact_still_','--','--include-ignored','--test-threads=1'],140)
    assert rc==0 and '2 passed; 0 failed' in text and 'exact_still_guide_limits ... ok' in text
    assert 'exact_still_metal_prefilters_match_fresh_filters_after_edits ... ok' in text
    l.write(dict(stage=tag,owner=l.owner,tree=stages[tag],test_count=2,report_timing=False,log=l.digest(top/'qa/guide-proof.log')),top/'unit.json')
    raise SystemExit()
if part=='cargo':
    whole,status=test('workspace',base+['--workspace','--no-fail-fast','--','--test-threads=1','--skip','tests::gpu_matches_cpu_batched_animation'],440)
    assert 'bounded_guide_tiles_cover_every_lane_once ... ok' in whole
    raise SystemExit(status)
if part=='drain':
    text,rc=test('bounded',base+['-p','neoblender-render','--lib','core_metal_bounded_guide_drains_and_never_replays','--','--ignored','--test-threads=1'],85)
    assert rc==0 and '1 passed; 0 failed' in text
