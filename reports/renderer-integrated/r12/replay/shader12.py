import sys,os,time,subprocess as sp
from pathlib import Path
sys.path[:0]=['bench/integrated','bench/core']
from locked import REPORT,LOCK
import quiet
from studio_idle import Monitor
from check_only9 import tests_only
f=REPORT/'integrated/r12'
source=Path('crates/neoblender-render/src/metal_pt.metal')
names='NB_REF NB_UNCLAMPED NB_RECIPROCAL NB_BLUR NB_LAYER_MEAN NB_FIXED_REF NB_MATERIALS NB_CURVES NB_INLINE_OPAQUE NB_GLASS_WALK'.split()
def compile_all():
    for i,row in enumerate(['0011000000','0110001130','1110010000','0011001037']):
        assert LOCK.read_text().strip()==os.environ['INTEGRATED_LOCK_OWNER']
        busy=tests_only(Monitor().screen(quiet.competing()))
        for step in range(80):
            if not busy:break
            print('waiting before compilation',busy,time.ctime(),flush=True)
            time.sleep(1)
            assert LOCK.read_text().strip()==os.environ['INTEGRATED_LOCK_OWNER']
            busy=tests_only(Monitor().screen(quiet.competing()))
        if busy: return False
        p=Path('.integrate')/('shader12-'+str(i)+'.metal')
        p.write_text(''.join(f'#define {k} {v}\n' for k,v in zip(names,row))+source.read_text())
        with (f/f'shader-{i}.log').open('a') as log:
            rc=sp.run(['.integrate/check-metal',str(p)],stdout=log,stderr=sp.STDOUT,timeout=18).returncode
            print('compile',row,rc,time.ctime(),flush=True)
            if rc:return False
    return True
assert compile_all()
