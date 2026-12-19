"""Lock source before sampling. Resume by batch without touching earlier references."""
from pathlib import Path
import json, subprocess, sys, hashlib, shutil
import lease
from lease import root, reference
from products import shot

base=Path("target/vol5")
v=Path(__file__).parent
bp="/Applications/Blender.app/Contents/Resources/5.3/python/bin/python3.13"
frames=(*range(1,60,5),60)
names=("phone","stage","perfume")
def key(n,i):
    return n if i==36 else f"v5-{n}-{i:02d}"
def split(k):
    subprocess.run([bp,v.parent/'v2/split.py',k],check=True)

def take(n,i,count):
    k=key(n,i)
    src=root/(k+'.nb')
    dest=root/'hero'/k
    if n=='flask-old':
        data=(v.parent/"v3/flask.nb").read_bytes()
        assert hashlib.sha256(data).hexdigest()=="b14226e9f0277b3ed5153de23d04d78b1e9535713c723cc4cef0ec36e5db3a0d"
        assert data==Path('target/vol3/film/flask/035.nb').read_bytes()
    else:
        data=shot(n,(i-1)/59).encode()
        assert data==(Path('target/vol4/film')/n/f'{i-1:03d}.nb').read_bytes()
    if i==36 and n in names:
        assert lease.canonical(dest/(n+'.nb'))==lease.canonical(Path('target/vol4/film')/n/'035.nb')
        assert (dest/'holdout.png').is_file()
        return
    if not src.exists():src.write_bytes(data)
    assert src.read_bytes()==data
    if i in (1,60) and not (dest/'timings.jsonl').exists():
        old=root/'check'/f'{n}-{i:02d}'
        assert data==(old/(old.name+'.nb')).read_bytes()
        rows=[json.loads(s) for s in (old/'timings.jsonl').read_text().splitlines()]
        assert len(rows)==4 and all(r['seed']==117+7919*j and r['samples']==256 for j,r in enumerate(rows))
        dest.mkdir(exist_ok=True)
        shutil.copyfile(src,dest/src.name)
        for f in ['scene.json','reference-1024.png',*[f'sample{j:03d}.npy' for j in range(4)],'timings.jsonl']:
            shutil.copyfile(old/f,dest/f)
    reference(k,1920,256,count)
    if count==8:split(k)

if __name__=="__main__":
    # Use a frozen CPU export even when renderer binaries are rebuilt.
    if (base/'volume_ir').is_file():lease.examples=base
    for arg in sys.argv[1:]:
        if arg=='old':take('flask-old',36,8)
        elif arg in ('first','full'):
            for i in frames:
                for n in names:
                    take(n,i,4 if arg=='first' else 8)
        else:raise ValueError(arg)
