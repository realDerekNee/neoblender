"""Recover every isolated Git tree without checking it out or using the working index."""
import sys,os,csv,hashlib,tempfile,subprocess as sp,shutil
from pathlib import Path
r=Path(__file__).resolve().parent
w=Path('.integrate/rr21').resolve()
w.mkdir(parents=True,exist_ok=True)
assert sp.check_output(['git','branch','--show-current']).strip()==b'explore/renderer-integrated'
assert shutil.disk_usage(w).free>4*2**30
stages={z['name']:z['tree'] for z in csv.DictReader((r/'stages.csv').open())}
# The parent has the same bench/crates as 0fef68d8 but the original report subtree.
base='f1ebbe92d113f7de7e6a9aecde98fb8a66a82620'
sp.run(['git','diff','--quiet',base,(r/'base.txt').read_text().strip(),'--','.',':(exclude)reports'],check=True)
rebuilt={'base':base}
queue=[(key,'base',stages[key],None) for key in ('prior','aux')]+list(csv.reader((r/'local.csv').open()))
with tempfile.TemporaryDirectory(dir=w) as d:
    env=dict(os.environ,GIT_INDEX_FILE=str(Path(d)/'index'))
    for key,parent,want,digest in queue:
        patch=(r/'series'/(key+('-overlay' if parent=='base' else '')+'.patch')).read_bytes()
        if digest is not None:assert digest==hashlib.sha256(patch).hexdigest()
        sp.run(['git','read-tree',rebuilt[parent]],env=env,check=True)
        sp.run(['git','apply','--cached','--whitespace=nowarn','-'],env=env,input=patch,check=True)
        actual=sp.check_output(['git','write-tree'],env=env).decode().strip()
        assert actual==want==stages[key],(key,actual,want)
        rebuilt[key]=actual
assert set(rebuilt)==set(stages)|{'base'}
print(len(stages),'exact isolated trees, base',base)
