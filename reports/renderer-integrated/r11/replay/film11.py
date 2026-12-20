"""Work through a single scene, yielding at complete lossless segment boundaries."""
from pathlib import Path
import os,sys,json,time,subprocess as sp
sys.path.insert(0,'bench/integrated')
from phone import out,src,movie,mid,cycles,reference
from film_parts import segment,PARTS,join,stem
from locked import LOCK
assert os.environ['INTEGRATED_LOCK_OWNER']==LOCK.read_text().strip()
def room(sec):
    return time.time() + sec < min(LOCK.stat().st_mtime+342,float(os.environ['INTEGRATED_STOP_AT'])-12)
if not (out/'temporal.json').exists():
    assert not (out/'temporal.log').exists()
    movie()
if not reference.is_file():
    cycles('r256',[90])
if not (out/'mid.json').is_file():mid()
for i,(a,b) in enumerate(PARTS):
    name=out/stem(a,b)
    if name.with_suffix('.json').exists():continue
    assert not name.with_suffix('.log').exists()
    if not room(120 if i==0 else 144):sys.exit()
    print(time.ctime(),'segment',a,b,flush=True)
    segment(out,src,a,b)
if room(48) and not (out/'cycles96.json').exists():
    join(out)
if not (out/'cycles96.json').exists():sys.exit()
for start in range(0,181,4):
    frames=[i for i in range(start,min(start+4,181)) if not (out/f'r256/{i:03d}.png').is_file()]
    if frames:
        if not room(55):sys.exit()
        cycles('r256',frames)
if room(100):
    sp.run([sys.executable,'bench/integrated/stability.py','r11','cycles'],check=True)
