from pathlib import Path
import os,sys,shutil,time,subprocess as sp
sys.path[:0]=['bench/integrated']
from locked import LOCK,REPORT
o=REPORT/'integrated/r12'
z=o/'post-r7'
z.mkdir(exist_ok=True)
def left():
    assert LOCK.read_text().strip()==os.environ['INTEGRATED_LOCK_OWNER']
    return min(float(os.environ['INTEGRATED_STOP_AT'])-8,LOCK.stat().st_mtime+int(sys.argv[1]))-time.time()
def run(label,*args):
    print(time.ctime(),label,'budget',int(left()))
    with (z/(label+'.log')).open('x') as f:
        ret=sp.run([sys.executable,*args],stdout=f,stderr=sp.STDOUT)
    print(time.ctime(),label,ret.returncode)
    if ret.returncode:
        raw=''.join(q.read_text(errors='replace') for q in o.glob('metal-*/integrated12/run.log'))
        if label=='metal' and 'DISCARD {' in raw and 'None' in raw and not any(s in raw for s in ['Metal command buffer error','GPU Hang','kIOGPU','Metal retry','fallback','lost or expired']):
            folder=o/'discarded'/os.environ['INTEGRATED_LOCK_OWNER']
            folder.mkdir(exist_ok=True,parents=True)
            for q in [*o.glob('metal-*'),z/'metal.log']:
                if not (folder/q.name).exists():q.rename(folder/q.name)
            print('quarantined non-timed tests after concurrent activity')
            return
        ret.check_returncode()
if not (z/'metal.log').exists() and left()>46:
    run('metal','.integrate/r7gate12.py','metal')
for f in [o/'receipt.json',o/'revision.txt',*o.glob('*-*.csv')]:
    if f.name.startswith(('metal-','cpu-','receipt','revision')):shutil.copy2(f,z)
for g in ('cpu-product','cpu-physics','metal-product','metal-physics'):
    if (o/g/'integrated12/revision.txt').exists():
        d=z/g/'integrated12'
        d.mkdir(parents=True,exist_ok=True)
        for k in ['revision.txt','settings.json','inputs.json','data.jsonl','run.log']:
            if (o/g/'integrated12'/k).exists():shutil.copy2(o/g/'integrated12'/k,d/k)
if not (z/'reference.log').exists() and left()>32:
    run('reference','.integrate/phys12.py','metal')
if left()>2: sp.run([sys.executable,'bench/integrated/summary.py','r12'],check=True)
