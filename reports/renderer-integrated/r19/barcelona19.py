"""Diagnose retained display output, never substitute for the linear criterion."""
from pathlib import Path
import json,hashlib,csv
import numpy as np
from PIL import Image
r=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def frame(f):
    return np.asarray(Image.open(f).convert('RGB'),dtype=np.float32)
out=[]
for i,seed in enumerate((17431,7927),1):
    old,now=[r.parent/f'r{n}'/'evidence/barcaC' for n in (18,19)]
    controls=[read(d/f'cycles{i}/result.json')['result'] for d in (old,now)]
    assert all(controls[0][k]==controls[1][k] for k in ('transport','version','configured','project_device'))
    ref=read(now/f'reference-{i}.json')
    assert ref['target']==read(old/f'reference-{i}.json')['target']
    f=Path(ref['path'])
    avg=(frame(f/'256-233.png')+frame(f/'256-9941.png'))*.5
    for v,d in [(18,old),(19,now)]:
        for name,url in [('cycles',f'cycles{i}/32-{seed}.png'),('neo',f'post{i}/2.png')]:
            path=d/url
            h=hashlib.sha256(path.read_bytes()).hexdigest()
            assert h==dict((b,c) for b,_,c in read(d/'manifest.json')['files'])[url]
            actual=frame(path)
            assert actual.shape==avg.shape
            err=actual-avg
            signed=err.mean(axis=-1)
            mae=np.abs(err).mean(axis=-1)
            gh,gw=mae.shape
            q=mae.reshape(6,gh//6,8,gw//8).mean(axis=(1,3))
            y,x=map(int,np.unravel_index(np.argmax(q),q.shape))
            metrics=read(d/f'quality-{i}.json')[name]
            out.append(dict(version=v,seed=seed,renderer=name,sha=h,linear_bias=metrics['bias_pct'],linear_noise=metrics['noise_pct'],display_mae=float(mae.mean()),display_signed=float(signed.mean()),fraction_abs20=float((mae>20).mean()),worst_column=x,worst_row=y,tile_mae=float(q.max())))
            print(v,seed,name,*(round(out[-1][z],4) for z in ('linear_bias','display_mae','display_signed','fraction_abs20')),x,y)
with (r/'barca-display.csv').open('w') as stream:
    w=csv.DictWriter(stream,fieldnames=out[0].keys(),lineterminator='\n')
    w.writeheader();w.writerows(out)
