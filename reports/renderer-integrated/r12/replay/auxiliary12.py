"""Only run unscored validation in spare time. No new scene or timing trial."""
from pathlib import Path
import time, os, sys, subprocess as sp
sys.path.insert(0,'bench/integrated')
from locked import LOCK,REPORT
o=REPORT/'integrated/r12'
def left():
    assert LOCK.read_text().strip()==os.environ['INTEGRATED_LOCK_OWNER']
    return min(float(os.environ['INTEGRATED_STOP_AT'])-8,LOCK.stat().st_mtime+int(sys.argv[1]))-time.time()
def call(script,*args):
    print(time.ctime(),'validation',script,round(left()),flush=True)
    sp.run([sys.executable,'.integrate/'+script+'.py',*args],check=True)
if (not (o/'physics/metal-reference.csv').exists() or not (o/'post-r7/metal-physics-needle.csv').exists()) and left()>55:
    call('gates12',sys.argv[1])
if len(list((o/'motion').glob('*/receipt.json')))<7 and left()>96:
    call('motion12')
    call('score-motion12')
if left()>95 and (not (o/'workspace.log').exists() or not (o/'metal-correctness.log').exists()):
    call('qa12',sys.argv[1])
