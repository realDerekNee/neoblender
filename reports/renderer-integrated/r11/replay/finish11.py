"""Keep clean untimed raw streams. Consume no second timing attempt for any launched measurement."""
import sys,time,os,json,subprocess as sp,shutil
from pathlib import Path
sys.path.insert(0,'bench/integrated')
from locked import LOCK,REPORT
s=sys.argv[1]
o=REPORT/'integrated/r11'
b=Path('target/production')/s/'int11'
def left():
    assert LOCK.read_text().strip()==os.environ['INTEGRATED_LOCK_OWNER']
    return min(float(os.environ['INTEGRATED_STOP_AT']),LOCK.stat().st_mtime+550)-time.time()
for i in range(4):
    log=b/f'cycles_512r.p{i}.log'
    if log.exists() and not log.with_suffix('.json').exists():
        st=log.read_text()
        if not ('DISCARD {' in st and 'None' in st and 'end '+os.environ['INTEGRATED_LOCK_OWNER']+' 0' in st):
            raise SystemExit(76)
        a=o/'discarded'/s/(str(i)+'-'+os.environ['INTEGRATED_LOCK_OWNER'])
        a.mkdir(exist_ok=False,parents=True)
        for f in [log,b/f'cycles_512r.{i}.linear',b/'cycles_512r.png']:
            if f.exists():shutil.move(f,a/f.name)
if not (b/'cycles_512r.json').exists() and left()>111:
    sp.run([sys.executable,'.integrate/pre8.py'],check=True)
    sp.run([sys.executable,'.integrate/cycles11.py',s,'ref'],check=True)
if (b/'cycles_512r.json').exists() and (b/'cycles_32.json').exists():
    sp.run([sys.executable,'bench/integrated/measure.py','r11','production'])
    if left()>66:sp.run([sys.executable,'.integrate/energy11.py','r11',s],check=True)
