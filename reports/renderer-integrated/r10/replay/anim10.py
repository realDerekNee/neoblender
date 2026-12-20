import os,sys,time,subprocess as sp
from pathlib import Path
sys.path[:0]=['bench/integrated','bench/core']
import quiet
from studio_idle import Monitor
from check_only9 import tests_only
from scene_profile import flag,from_file
from locked import REPORT,LOCK
o=REPORT/'integrated/r10'
exe='target/release/deps/neoblender_render-9c81fd1e4ee86814'
def check():
    assert LOCK.read_text().strip()==os.environ['INTEGRATED_LOCK_OWNER']
    busy=tests_only(Monitor().screen(quiet.competing()))
    if busy:raise SystemExit(75)
    return min(float(os.environ['INTEGRATED_STOP_AT']),LOCK.stat().st_mtime+335)-time.time()
for label,opts in [('scene',dict(NB_SCENE_TRANSPORT=flag(from_file(o,'film')))),
                   ('native-repeat',{}),('history-barrier',dict(NB_HISTORY_STATS='1')),
                   ('no-history',dict(NB_ANIM_TEMPORAL_REUSE='0'))]:
    target=o/'anim'/label
    if target.with_suffix('.log').exists(): continue
    if check()<39:break
    with target.with_suffix('.log').open('w') as log:
        binary=exe
        cmd=[binary,'tests::core_animation_audit','--exact','--ignored','--nocapture','--test-threads=1']
        job=sp.run(cmd,env=dict(os.environ,NB_CORE_AUDIT_DIR=str(target),RAYON_NUM_THREADS='4',NB_RENDER_CORE='1',**opts),stdout=log,stderr=sp.STDOUT,timeout=min(56,int(check())-2))
    print('ANIMATION AUDIT',label,job.returncode,time.ctime())
    if quiet.discard_reason(target.with_suffix('.log').read_text(),test_binary=True):break
    check()

# Reserve the remaining room of the Classroom ticket for the missing raw reference only.
if (time.time()-LOCK.stat().st_mtime < 263 and check()>71 and (o/'workspace.log').exists()
    and (o/'client-ref-classroom.pid').read_text().strip()==os.environ['INTEGRATED_LOCK_OWNER']
    and not (o/'post-reference.log').exists() and not (o/'finish-reference.log').exists()
    and not any(quiet.discard_reason(p.read_text(),test_binary=True) for p in (o/'anim').glob('*.log'))):
    print(time.ctime(),'remaining unscored reference',flush=True)
    with (o/'finish-reference.log').open('w') as log:
        ref=sp.run(['/bin/zsh','.integrate/finish-reference10.sh'],stdout=log,stderr=sp.STDOUT)
    print('raw reference',ref.returncode,time.ctime(),flush=True)
