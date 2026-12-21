"""Match bench/production/run.py's CPU post-capture stage before invoking production."""
from pathlib import Path
import json,hashlib,sys
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
sys.path.insert(0, str(Path('bench/production').resolve()))
from height_fields import finish

def complete(base,record):
    base=Path(base)
    materials=json.loads((base/'scene.json').read_text())['materials']
    count,side=record['tiles'],record['atlas_side']
    if count<0 or (count and side<1):raise ValueError('invalid atlas metadata')
    def split(i):
        with Image.open(base/f'tiles{i}.tga') as atlas:
            if atlas.size!=(384*side,384*side):raise ValueError('bad tile atlas dimensions')
            for k in range(min(side*side,count-i*side*side)):
                x,y=k%side*384,(side-1-k//side)*384
                index=i*side*side+k
                atlas.crop((x,y,x+384,y+384)).save(base/f'map{index}.png',compress_level=1)
    with ThreadPoolExecutor(max_workers=3) as pool:
        if count:list(pool.map(split,range((count+side*side-1)//(side*side))))
    finish(base,materials)
    def all_ids(tree):
        if isinstance(tree,dict):
            for k,v in tree.items():
                if (k=='tile' or k.endswith('_tile')) and type(v) is int and v>=0:
                    yield v
                else:yield from all_ids(v)
        if isinstance(tree,list):
            for child in tree:yield from all_ids(child)
    needed=set(all_ids(materials))
    existing={int(p.stem[3:]) for p in base.glob('map*.png')}
    if needed-existing:raise ValueError(f'missing material maps {sorted(needed-existing)}')
    files={}
    for i in sorted(existing):
        p=base/f'map{i}.png'
        with Image.open(p) as im:
            im.verify()
        with p.open('rb') as f:files[p.name]=hashlib.file_digest(f,'sha256').hexdigest()
    return dict(atlas_side=side,count=count,referenced=sorted(needed),verified=len(files),files=files)

if __name__=='__main__':
    import lane13 as l
    d=l.o/'production/monster'
    base=Path('target/production/monster/int13')
    copy=Path('.integrate/maps13')
    copy.mkdir(exist_ok=False)
    # Isolated hard links to inputs. height_fields.finish consumes only the links in this new directory.
    before=l.read(d/'capture.json')['files']
    for fn in before:
        path=base/fn
        if fn=='scene.json' or path.suffix in ('.npy','.tga'):
            assert l.digest(path)==before[fn]
            (copy/fn).hardlink_to(path)
    record=complete(copy,l.read(d/'capture_scene/result.json'))
    assert all(l.digest(base/fn)==sha for fn,sha in before.items())
    l.write(record,d/'material-maps.json')
    print(record['count'],record['verified'],len(record['referenced']),'all original capture hashes intact')
