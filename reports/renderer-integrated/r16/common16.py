from pathlib import Path
import sys,os,hashlib,time,shutil,json,statistics,csv
root=Path.cwd()
r=Path(__file__).resolve().parent
v=root/'.integrate/rr15'
w=root/'.integrate/rr16'
sys.path.insert(0,str(v))
sys.path.insert(0,str(w))
import lane16 as l
stages={z['name']:z['tree'] for f in ('stages.csv','features.csv') if (r/f).exists() for z in csv.DictReader((r/f).open())}
def bind(name,engine):
    assert name in stages
    l.binary=w/'bin'/name/'gpu_bench'
    build=l.read(l.binary.parent/'build.json')
    assert stages[name]==build['tree'] and l.digest(l.binary.with_name(engine))==build['sha256'][engine]
    l.head=build['tree']
    return l.binary.with_name(engine)
def start(label):
    assert __debug__ and l.owner and not (r/label).exists()
    l.budget=550
    assert l.timeleft()>45
    l.eligible=l.eligibility()
    assert l.eligible and shutil.disk_usage(w).free>500*2**20
    (r/label).mkdir()
def retire(path):
    path=Path(path)
    assert r in path.resolve().parents and path.suffix in ('.npy','.f32','.bin','.png','.exr','.rgb','.rgba','.dat') and not path.is_symlink()
    with (r/'intermediates.csv').open('a') as f:csv.writer(f,lineterminator='\n').writerow([path.relative_to(r),path.stat().st_size,l.digest(path)])
    path.unlink()
