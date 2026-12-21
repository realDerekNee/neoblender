"""Prepare immutable, isolated Git trees and never move the integrated worktree or its index."""
import csv,os,sys,subprocess as sp,json,hashlib
from pathlib import Path
r=Path(__file__).resolve().parent
base=(r/'base.txt').read_text().strip()
w=Path('.integrate/rr16').resolve()
env=dict(os.environ,GIT_INDEX_FILE=str(w/'stages.index'))
def git(*cmd):return sp.check_output(['git',*cmd],env=env,text=True).strip()
assert git('branch','--show-current')=='explore/renderer-integrated'
git('read-tree',base)
rows=[]
def record(name,s):
 tree=git('write-tree')
 print(name,s,tree,flush=True)
 rows.append(dict(name=name,source=s,tree=tree))
def apply(name,s):
 if s.endswith('.patch'):
    diff=Path(s).read_bytes()
    src=hashlib.sha256(diff).hexdigest()
 else:
    src=git('rev-parse',s)
    diff=sp.check_output(['git','diff','--binary',s+'^',s])
 p=sp.run(['git','apply','--cached','--whitespace=nowarn','-'],input=diff,env=env,capture_output=True)
 if p.returncode:raise RuntimeError(p.stderr.decode())
 record(name,src)
record('base',base)
apply('transmission','87256bb7')
apply('layered-tests','d9761396')
apply('normal','a993c29e')
prev=rows[-1]['tree']
apply('glass-test','e89f5b49')
git('read-tree',prev)
for n,s in [('textures','61e2b953'),('bump','0b6148a9'),('direct','74eded51'),('exposure','106807c4'),('scalar','e26e840a'),('zero','02a2322e'),('contact1','572a07fe'),('contact2','c9ef3fde'),('contact3','2a118e08')]:
    apply(n,s)
apply('cpu',str(r.parent/'r15/window/intrinsic-energy.patch'))
apply('coverage',str(r.parent/'r15/candidate/native-coverage.patch'))
with (r/'stages.csv').open('w') as f:
 c=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
 c.writeheader();c.writerows(rows)
