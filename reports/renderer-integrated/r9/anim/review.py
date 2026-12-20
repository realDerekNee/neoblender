"""Audit identical commands separately. Never replace a baseline by an experiment."""
from pathlib import Path
import csv,re,json,sys
from PIL import Image
import numpy as np
base=Path(__file__).resolve().parent
rows=[]
images=[]
for mode in ['six-metal','native','scene','native-repeat','hold-geometry','hold-saved','history-barrier','no-history']:
    p=base/(mode+'.log')
    if mode=='native':p=base.parent/'metal-correctness.log'
    if mode=='six-metal':p=base.parent/'six-metal.log'
    if not p.is_file():continue
    s=p.read_text(errors='replace')
    if 'core_animation_audit' not in s:continue
    fail=re.search(r'(\w+) frame (\d+) direct=(\w+) (\S+) dB',s)
    audits=re.findall(r'AUDIT,([^\n]+)',s)
    ok=('test tests::core_animation_audit ... ok' in s or (len(audits)==10 and 'test result: ok.' in s)) and not fail
    rows.append(dict(run=mode,variant='hold' if mode.startswith('hold-') else 'frozen',complete_pairs=len(audits),
                     status='PASS' if ok else 'FAIL' if fail else 'INCOMPLETE',first_fail=fail[0] if fail else ''))
    for a in sorted((base/mode).glob('*_serial.png')):
        key=a.name.removesuffix('_serial.png')
        b=a.with_name(key+'_batch.png')
        def pix(path):return np.array(Image.open(path).convert('RGBA'),dtype=np.float64)
        d=abs(pix(a)-pix(b));err=d.max(axis=-1);y,x=np.nonzero(err>0)
        psnr=-10*np.log10(max(1e-16,np.mean(d**2)/255**2))
        images.append(dict(run=mode,frame=key,pixels=len(x),over24=int((err>24).sum()),max=int(d.max()),
                          worst_xy=','.join(map(str,np.unravel_index(np.argmax(err),err.shape)[::-1])),
                          db_rgba=psnr,ok=psnr>55))
        if fail and key=='_'.join([fail[1],fail[3],fail[2]]):
            assert abs(psnr-float(fail[4]))<1.e-6
for k,seq in [('attempts',rows),('pixel-difference',images)]:
    if not seq:continue
    with (base/(k+'.csv')).open('w') as f:
        w=csv.DictWriter(f,fieldnames=seq[0])
        w.writeheader()
        w.writerows(seq)
print([(r['run'],r['status'],r['first_fail']) for r in rows])
