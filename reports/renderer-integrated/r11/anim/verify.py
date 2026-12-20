"""Inspect every serial/paired receipt and the actual problem frames at both return modes."""
import csv, json, hashlib, re, math
from pathlib import Path
import numpy as np
from PIL import Image
root=Path(__file__).resolve().parent
def digest(x):return hashlib.sha256(x.read_bytes()).hexdigest()
def output(name,rows):
    if not rows:return
    with (root/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
allruns=[]; pairs=[]
paths = {p.stem:p for p in sorted(root.glob('*.log'))}
for name,log in [('six','six-metal.log'),('native','metal-correctness.log')]:
    if (root.parent/log).exists():paths[name]=root.parent/log
for label,path in paths.items():
    text=path.read_text()
    if label in ('six','native'):
        if 'test tests::core_animation_audit ...' not in text:continue
        text=text.split('test tests::core_animation_audit ...',1)[1]
        text=re.split(r'^test \S+ \.\.\. |^test result:',text,1,flags=re.M)[0]
    trials=[l[l.index('AUDIT,'):].split(',') for l in text.splitlines() if 'AUDIT,' in l]
    jobs={(r[1],r[5]):r for r in trials}
    valid=(len(jobs)==len(trials)==10 and all(int(r[6])==12 and float(r[-1])>55 for r in trials)
           and (bool(re.search(r'^ok$',text,re.M)) if label in ('six','native') else 'test result: ok. 1 passed' in text) and not re.search(r'GPU Hang|CPU fallback|DISCARD|kIOGPU|error:|panicked',text))
    for case,i in [('glass',11),('reuse',4)]:
        for direct in ('false','true'):
            fs=[root/label/f'{case}_{direct}_{i}_{t}.png' for t in ('serial','batch')]
            if not all(p.exists() for p in fs):valid=False;continue
            a,b=[np.asarray(Image.open(p).convert('RGBA'),dtype=np.float64) for p in fs]
            err=np.abs(a-b)
            db=-10*math.log10(max(1e-16,float(np.mean(err**2))/255**2))
            pairs.append(dict(run=label,case=case,index=i,direct=direct,rgba_psnr=db,changed=int((err.max(2)!=0).sum()),max_diff=int(err.max()),serial=digest(fs[0]),batch=digest(fs[1])))
            valid=valid and db>55
    fail=re.search(r'(\w+) frame (\d+) direct=(true|false) ([0-9.]+) dB', text)
    errors=[float(r[-1]) for r in trials]
    if fail:errors.append(float(fail[4]))
    reason=fail[0] if fail else 'Metal Hang' if 'kIOGPU' in text else '' if valid else 'incomplete'
    allruns.append(dict(run=label,groups=len(jobs),frames=sum(int(r[6]) for r in jobs.values()),
                        worst_db=min(errors,default=None) if 'kIOGPU' not in text else '',passed=bool(valid),reason=reason))
output('checks.csv',allruns)
output('frames.csv',pairs)
print('animation',len(allruns),'runs,',sum(r['frames'] for r in allruns),'frame comparisons,',sum(r['passed'] for r in allruns),'passed')
