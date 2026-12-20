"""Use the pre-registered R8 region, two vertical edges and centre. Never a scoring input."""
from pathlib import Path
import sys,json,csv,subprocess,hashlib
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter,maximum_filter
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
out=Path(__file__).resolve().parent
root=out.parents[2]/"r8"
ref=root/'references/perfume_glass/common.png'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return np.asarray(Image.open(p).convert("RGB"),float)
paths={'ref8192':ref}
for p in sorted((root/'stills').glob('perfume_glass-*/result.json')):
    m=json.loads(p.read_text())
    assert m['head']==(root/'revision.txt').read_text().strip()
    q=Path(m['row']['png'])
    assert sha(q)==m['png_sha256'] and sha(ref)==m['ref_sha256']
    paths[p.parent.name[14:]]=q
data={k:load(p) for k,p in paths.items()}
crops={'left':(505,304,550,475),'right':(710,304,775,475),'center':(550,304,710,475),'dark619':(619,393,678,462),'cap':(505,232,775,304),'reflection':(495,525,785,720)}
rows=[]
def analyze(rgb):
    y=rgb @ np.array([.2126,.7152,.0722])
    hp=y-gaussian_filter(y,1.1)
    peak=np.argwhere((hp>=45)&(hp==maximum_filter(hp,size=3)))
    return y,hp,peak
for region,(x,y,x1,y1) in crops.items():
    patch=lambda a: a[y:y1,x:x1]
    truth=patch(data['ref8192'])
    t,ht,p=analyze(truth)
    for name,a in data.items():
        z=patch(a)
        u,hu,q=analyze(z)
        d=cdist(p,q)
        i,j=linear_sum_assignment(np.where(d<=2,d,1.e6))
        a1,b1=linear_sum_assignment(np.where(d<=1,d,1.e6))
        rows.append(dict(trial=name,region=region,area=u.size,strong_pixels=int((u>199.99999).sum()),
                         hp45_pixels=int((hu>=45).sum()),hp45_peaks=len(q),matched_2px=int((d[i,j]<=2).sum()),matched_1px=int((d[a1,b1]<=1).sum()),
                         mae=float(abs(z-truth).mean()),rmse=float(np.mean((z-truth)**2)**.5),
                         off24=int((np.abs(z-truth).max(-1)>24).sum()),hf=float(hu.std())))
with (out/'highlights.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
# The contact sheet is a lossless dump of observed pixels, repeated 2x each way.
assert (root/'revision.txt').read_text().startswith('6ae2578f')
for seed in (365,2027,7919):
    names=['ref8192','cycles','core-'+str(seed)]
    original=np.hstack([data[k][224:720,490:790] for k in names])
    samples=original.repeat(2,0).repeat(2,1).astype('uint8')
    target=out/('r8-200pct-'+str(seed)+'.png')
    Image.fromarray(samples).save(target)
    assert np.array_equal(load(target),samples)
    print(target,sha(target),names)
