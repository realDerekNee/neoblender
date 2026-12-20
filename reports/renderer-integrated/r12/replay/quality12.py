"""Work only on non-timing outputs when a verified CPU-only reference is active.
The official runner uses the original full check, never this command allowlist.
"""
import os, sys, time, subprocess as sp
from pathlib import Path
sys.path[:0]=['bench/integrated']
from locked import LOCK,ROOT,REPORT
import pidwatch12
o=REPORT/'integrated/r12'
py=sys.executable
label=sys.argv[1]
owner=os.environ['INTEGRATED_LOCK_OWNER']
def left():
    assert LOCK.read_text().strip()==owner
    return min(LOCK.stat().st_mtime+548,float(os.environ['INTEGRATED_STOP_AT'])-8)-time.time()
def run(*args,budget=40):
    print(time.ctime(),round(left()),'unscored',*args,flush=True)
    if left()<budget:raise SystemExit(74)
    sp.run([py,*args],env=dict(os.environ,R12_UNSCORED='1'),check=True)
def checks():
    if left()>79 and (not (o/'physics/metal-reference.csv').exists() or not (o/'post-r7/metal-physics-needle.csv').exists()):
        run('.integrate/gates12.py','509',budget=65)
def motion():
    if left()>105 and len(list((o/'motion').glob('*/receipt.json')))<7:
        run('.integrate/motion12.py',budget=92)
        run('.integrate/score-motion12.py',budget=4)
def independent():
    budget={'monster-clean':335,'classroom':365,'speaker-clean':256,'water-fresh':321,'perfume-clean':251}.get(label,600)
    if left()<budget:return
    if sp.run([py,'.integrate/window12.py']).returncode:return
    if sp.run([py,'.integrate/pre8.py']).returncode:return
    if left()<budget-10:return
    assert 'R12_UNSCORED' not in os.environ
    print('new exclusive preflight passed, formal drivers retain their own full process checks')
    if label=='perfume-clean':
        sp.run([py,'.integrate/product12.py','perfume_glass'],check=True)
    else:sp.run([py,'.integrate/batch12.py',label],check=True)
    raise SystemExit(0)
checks()
if label in ('monster-clean','classroom'):
    scene=label.split('-')[0]
    run('.integrate/real12.py',scene,budget=70)
    motion()
    if scene=='monster' and not (o/'hops/monster.log').exists() and left()>174:
        run('.integrate/runhops12.py','hops',budget=170)
    independent()
    if not (o/'workspace.log').exists() and left()>95:
        run('.integrate/qa12.py',str(min(492,int(time.time()-LOCK.stat().st_mtime)+208)),budget=85)
    if left()>195 and time.time()-LOCK.stat().st_mtime<332:
        run('.integrate/cycles12.py',scene,'ref',budget=173)
elif label in ('speaker-clean','perfume-clean','water-fresh'):
    scene={'speaker-clean':'speaker_light','perfume-clean':'perfume_glass','water-fresh':'water'}[label]
    if scene=='perfume_glass' and not (o/'hops/perfume.log').exists():
        run('.integrate/runhops12.py','speed',budget=53)
    motion()
    if scene=='water':
        if not (o/'reference/water/receipt.json').exists():run('.integrate/water12.py',budget=145)
    elif not (o/'references'/scene/'receipt.json').exists():
        run('.integrate/reference12.py',scene,budget=179)
    independent()
    if left()>118:run('.integrate/qa12.py','464',budget=94)
else:
    motion();run('.integrate/qa12.py','380',budget=95)
print(time.ctime(),'validation only; no eligible timings in this window')
