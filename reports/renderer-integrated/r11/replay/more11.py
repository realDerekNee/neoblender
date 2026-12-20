from pathlib import Path
import sys,subprocess as sp,time,os
sys.path.insert(0,'bench/integrated')
from locked import LOCK,REPORT
o=REPORT/'integrated/r11'
label=sys.argv[1]
def left():
    assert LOCK.read_text().strip()==os.environ['INTEGRATED_LOCK_OWNER']
    return min(float(os.environ['INTEGRATED_STOP_AT']),LOCK.stat().st_mtime+550)-time.time()
def call(*args,limit=65):
    print(time.ctime(),int(left()),*args)
    if left()<limit:raise SystemExit(74)
    sp.run([sys.executable,*args],check=True)
if label in ('perfume','phone','speaker'):
    call('.integrate/product11.py',dict(perfume='perfume_glass',phone='phone_dark',speaker='speaker_light')[label])
    if left()>296 and not (o/'anim/scene.log').exists():call('.integrate/anim11.py')
elif label=='water':
    call('.integrate/water11.py')
    call('bench/integrated/stills.py','r11','water-cycles','water',limit=122)
    call('.integrate/energy11.py','r11','water')
elif label=='volume':
    os.environ['INTEGRATED_VOLUME_PARTS']='1'
    call('bench/integrated/volume.py','r11','reference')
    del os.environ['INTEGRATED_VOLUME_PARTS']
    call('bench/integrated/volume.py','r11','native','reference','score')
    call('.integrate/energy11.py','r11','volume')
elif label.startswith('film'):
    call('.integrate/film11.py','r11')
elif label=='checks':
    call('.integrate/checks11.py')
    call('.integrate/verify11.py',limit=179)
    if left()>305 and not (o/'anim/scene.log').exists():call('.integrate/anim11.py')
    if left()>321 and not (o/'cloth/quad.log').exists():call('.integrate/cloth11.py',limit=154)
elif label=='cloth':
    call('.integrate/cloth11.py')
else:raise SystemExit(2)
