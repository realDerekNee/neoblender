"""Localize residuals in accepted raw trials. These regions never determine certification."""
from pathlib import Path
import numpy as np,csv,json,hashlib
from PIL import Image
o=Path(__file__).resolve().parents[1]
def rgb(p):return np.asarray(Image.open(p).convert('RGB'),np.float64)
rows=[]
for scene in ('classroom','monster'):
    f=Path('target/production')/scene/'int12'
    ref=Path('.integrate/r12-cross')/scene
    a,b=(np.load(ref/f'all-{i}.npy').astype(np.float64) for i in (0,1))
    assert np.isfinite(a).all() and a.shape==b.shape
    control=rgb(f/'cycles_32.png')
    assert control.shape==a.shape
    for entry in sorted(f.glob('neo_[0-9]*.json')):
        name=entry.stem
        doc=json.loads(entry.read_text())
        p=entry.with_suffix('.png')
        assert hashlib.sha256(p.read_bytes()).hexdigest()==doc['png_sha256']
        image=rgb(p)
        assert image.shape==a.shape
        h,w,_=a.shape
        out=[]
        for y in range(0,h,180):
            for x in range(0,w,160 if w==1920 else 180):
                sl=np.s_[y:y+180,x:x+(160 if w==1920 else 180)]
                ra,rb=a[sl],b[sl]
                ca,cb=control[sl]-ra,control[sl]-rb
                na,nb=image[sl]-ra,image[sl]-rb
                delta_a=np.mean(na**2-ca**2)
                delta_b=np.mean(nb**2-cb**2)
                out.append(dict(scene=scene,trial=name,x=x,y=y,width=ra.shape[1],height=ra.shape[0],
                    delta_mse_a=delta_a,delta_mse_b=delta_b,worse_both=bool(min(delta_a,delta_b)>0),
                    neo_mae=np.abs(na).mean(),cycles_mae=np.abs(ca).mean(),delta_cross=(na*nb-ca*cb).mean()))
        rows.extend(sorted(out,key=lambda r:-r['delta_cross']))
        print(scene,name,'worse both',sum(r['worse_both'] for r in out),'of',len(out),'largest',rows[-len(out)])
if rows:
    with (o/'independent/regions.csv').open('w') as dest:
        w=csv.DictWriter(dest,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
