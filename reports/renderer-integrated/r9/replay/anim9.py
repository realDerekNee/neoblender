import os,sys,time,subprocess as sp
from pathlib import Path
sys.path[:0]=['bench/integrated','bench/core']
import quiet
from studio_idle import Monitor
from check_only9 import tests_only
from scene_profile import flag,from_file
from locked import REPORT,LOCK
o=REPORT/'integrated/r9'
exe='target/release/deps/neoblender_render-9c81fd1e4ee86814'
def check():
    assert LOCK.read_text().strip()==os.environ['INTEGRATED_LOCK_OWNER']
    busy=tests_only(Monitor().screen(quiet.competing()))
    if busy:raise SystemExit(75)
    return min(float(os.environ['INTEGRATED_STOP_AT']),LOCK.stat().st_mtime+335)-time.time()
for label,opts in [('scene',dict(NB_SCENE_TRANSPORT=flag(from_file(o,'film')))),
                   ('hold-geometry',{}), ('hold-saved',dict(NB_SCENE_TRANSPORT=flag(from_file(o,'film')))),('native-repeat',{}),('history-barrier',dict(NB_HISTORY_STATS='1')),
                   ('no-history',dict(NB_ANIM_TEMPORAL_REUSE='0'))]:
    target=o/'anim'/label
    if target.with_suffix('.log').exists(): continue
    if check()<39:break
    with target.with_suffix('.log').open('w') as log:
        binary = '.integrate/hold9' if label.startswith('hold-') else exe
        if label.startswith('hold-'):
            sp.run(['shasum','-a256','-c',o/'anim/experiment.sha256'],check=True,stdout=log)
        cmd=[binary,'tests::core_animation_audit','--exact','--ignored','--nocapture','--test-threads=1']
        job=sp.run(cmd,env=dict(os.environ,NB_CORE_AUDIT_DIR=str(target),RAYON_NUM_THREADS='4',NB_RENDER_CORE='1',**opts),stdout=log,stderr=sp.STDOUT,timeout=min(56,int(check())-2))
    print('ANIMATION AUDIT',label,job.returncode,time.ctime())
    if quiet.discard_reason(target.with_suffix('.log').read_text(),test_binary=True):break
    check()
