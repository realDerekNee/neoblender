from pathlib import Path
import os,sys,subprocess as sp,time
sys.path.insert(0,'bench/integrated')
from locked import ROOT,LOCK,REPORT
py=sys.executable
o=REPORT/'integrated/r12'
d=o/'volume'
b=ROOT/'target/vol2/hero/phone-r12'
def run(*args,limit=40):
    assert LOCK.read_text().strip()==os.environ['INTEGRATED_LOCK_OWNER']
    left=min(LOCK.stat().st_mtime+552,float(os.environ['INTEGRATED_STOP_AT'])-6)-time.time()
    print(time.ctime(),left,'seconds',args)
    if left<limit:raise SystemExit(74)
    sp.run([py,*args],check=True)
if not (d/'timings.jsonl').exists():
    run('.integrate/volume12.py','r12','reference',limit=115)
if not (d/'native.json').exists():
    run('.integrate/volume12.py','r12','native',limit=103)
run('.integrate/energy12.py','r12','volume',limit=66)
run('.integrate/volume12.py','r12','score',limit=11)
run('bench/integrated/summary.py','r12',limit=5)
