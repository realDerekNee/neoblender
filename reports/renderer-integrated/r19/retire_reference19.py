"""Remove only the two local untimed linear buffers created by the successful R19 tile trial."""
from pathlib import Path
import sys,csv,hashlib,json
r=Path(__file__).resolve().parent
w=Path('.integrate/rr19').resolve()
tmp=w/'tmp/ref-scanlands'
loc=r/'evidence/scanRefTiles'
assert not tmp.is_symlink() and tmp.resolve().parent==w/'tmp'
def read(fn):return json.loads(fn.read_bytes())
rec=read(tmp/'receipt.json')
receipt=read(loc/'manifest.json')
assert rec['label']=='scanRefTiles' and rec['owner']==receipt['owner'] and not receipt['rc']
assert set(f.name for f in tmp.iterdir())=={'receipt.json','256-233.rgb','256-9941.rgb'}
rows=read(loc/'ref/result.json')['result']['rows']
assert [(f['seed'],f['spp']) for f in rows]==[(233,256),(9941,256)]
check=[]
for f in rows:
    p=tmp/f"256-{f['seed']}.rgb"
    assert p.is_file() and not p.is_symlink() and p.stat().st_size==2538*1080*3*4
    assert hashlib.sha256(p.read_bytes()).hexdigest()==f['rgb_sha256']
    check.append((p,p.stat().st_size,f['rgb_sha256']))
assert (r/'evidence/scanSafe/manifest.json').is_file()
with (r/'retired-refs.csv').open('x') as buf:
    out=csv.writer(buf,lineterminator='\n')
    out.writerow(['file','bytes','sha256'])
    for f,size,h in check:
        out.writerow([f.name,size,h])
        f.unlink()
(tmp/'receipt.json').unlink()
tmp.rmdir()
print('released',sum(t[1] for t in check))
