from pathlib import Path
import sys,os,hashlib,time,shutil,json,statistics,csv
root=Path.cwd()
r=Path(__file__).resolve().parent
v=root/'.integrate/rr15'
w=root/'.integrate/rr20'
sys.path.insert(0,str(v))
sys.path.insert(0,str(w))
import lane20 as l
from fresh_timing20 import guard
guard(l)
stages={z['name']:z['tree'] for f in ('stages.csv',) if (r/f).exists() for z in csv.DictReader((r/f).open())}
def bind(name,engine):
    assert name in stages
    l.binary=w/'bin'/name/'gpu_bench'
    build=l.read(l.binary.parent/'build.json')
    assert stages[name]==build['tree'] and l.digest(l.binary.with_name(engine))==build['sha256'][engine]
    l.head=build['tree']
    return l.binary.with_name(engine)
def start(label):
    assert __debug__ and l.owner and os.environ['I20_LABEL']==label
    l.budget=548
    assert l.timeleft()>45
    l.eligible=l.eligibility()
    assert l.eligible and shutil.disk_usage(w).free>6*2**30
    return Path(os.environ['I20_JOBDIR'])
def retire(path):
    path=Path(path)
    base=Path(os.environ['I20_JOBDIR'])
    assert base in path.resolve().parents and not path.is_symlink()
    assert path.suffix.lower() in ('.film','.npy','.f32','.raw','.rgb','.bin','.albedo','.oidn','.exr','.dat','.rgba','.normal')
    with (base/'buffers.csv').open('a') as f:csv.writer(f,lineterminator='\n').writerow([path.relative_to(base),path.stat().st_size,l.digest(path)])
    path.unlink()
