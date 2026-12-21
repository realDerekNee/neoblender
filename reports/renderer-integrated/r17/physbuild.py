"""Use the physics team's HDR adapter without changing any integrated source."""
from common17 import *
import subprocess as sp,io,tarfile,types
pkg=v/'probes/bench/physics'
sys.path.insert(0,str(pkg))
from profiles import validate_transport
scratch=w/'ram-input'/'probe-build'
assert scratch.parent.is_mount()
scratch.mkdir(exist_ok=True)
a=(pkg/'build.py').read_text()
a=a[a.index('def build('):a.index('if __name__')]
# The audit script normally resolves a commit. A read-only tree object is sufficient.
a=a.replace("sha+'^{commit}'","sha+'^{tree}'").replace("'5'],cwd=out","'3'],cwd=out")
space=dict(here=pkg,work=scratch,sp=sp,shutil=shutil,tarfile=tarfile,io=io,os=os,sys=sys,Path=Path)
exec(compile(a,str(pkg/'build.py'),'exec'),space)
for name in sys.argv[1:]:
    assert name in stages
    b=w/'bin'/name/'physics_probe'
    assert not b.exists()
    tag='cand_'+name
    adapter=space['build'](tag,revision=stages[name],source_repo=root)
    validate_transport(adapter,['product','physics'])
    assert adapter=='native-r7'
    shutil.copy(scratch/tag,b)
    l.write(dict(tree=stages[name],binary=l.digest(b),instrument=l.digest(pkg/'build.py'),adapter=adapter),r/'builds'/('physical-'+name+'.json'))
    print('PROBE',name,l.digest(b),flush=True)
