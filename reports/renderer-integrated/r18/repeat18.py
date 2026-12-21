"""Display-domain two-seed check. Variance and bias for diagnosis, never a score."""
import json,csv,shutil,math
import numpy as np
from PIL import Image
from pathlib import Path
r=Path(__file__).resolve().parent
assert shutil.disk_usage(r).free>4*2**30
def rms(x):
    return float(np.sqrt(np.square(x).mean(dtype='float64')))
def pixels(f):
    with Image.open(f) as image:
        return np.array(image.convert('RGB'),np.float32)
results=[]
for tag in ('classC','mClass','rMonster','junkC','loneC','barcaC','raceC'):
    p=r/'evidence'/tag
    read=lambda file:json.loads((p/file).read_text())
    ticket=read('manifest.json')
    assert ticket['rc']==0
    files=[]
    for i,seed in [(1,17431),(2,7927)]:
        d=read(f'quality-{i}.json')
        assert d['owner']==ticket['owner'] and d['seed']==seed
        files.append((pixels(p/f'post{i}/2.png'),pixels(p/f'cycles{i}/32-{seed}.png')))
    (n0,c0),(n1,c1)=files
    assert n0.shape==c0.shape==n1.shape==c1.shape
    # Diagnostic only. Each Delta contains the residual of both renderers.
    # Average and split in display code values. No trimming fireflies.
    avg=(n0-c0+n1-c1)*.5
    a,b=rms(n0-n1),rms(c0-c1)
    results.append(dict(label=tag,owner=ticket['owner'],scene=d['scene'],height=n0.shape[0],width=n0.shape[1],neo_repeat_rms=a,cycles_repeat_rms=b,mean_pair_gap_rms=rms(avg),avg_r=float(avg[:,:,0].mean()),avg_g=float(avg[:,:,1].mean()),avg_b=float(avg[:,:,2].mean()),both_linear_checks=all(read(f'quality-{i}.json')['quality'] for i in (1,2))))
with (r/'repeat.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(results[0]),lineterminator='\n')
    w.writeheader();w.writerows(results)
for row in results:
    print(row['label'],*[round(row[k],2) for k in ['neo_repeat_rms','cycles_repeat_rms','mean_pair_gap_rms','avg_r','avg_g','avg_b']])
