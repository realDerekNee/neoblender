"""Raw paired measurements. Treat partial references as diagnostics only."""
import csv,json,sys,hashlib
import numpy as np
from PIL import Image
from pathlib import Path
from scipy.ndimage import gaussian_filter,maximum_filter,uniform_filter
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
q=Path(__file__).resolve().parent
o=q.parent
sys.path.insert(0,'bench/production')
from score import quality
from importlib.util import spec_from_file_location,module_from_spec
def save(name,rows):
    with (q/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def load(p):return np.asarray(Image.open(p).convert('RGB'),float)
def peaks(z):
    y=z @ np.array([.2126,.7152,.0722])
    hp=y-gaussian_filter(y,1.1)
    pts=np.argwhere((hp>=45)&(hp==maximum_filter(hp,size=3)))
    return int((y>=200).sum()),pts,float(hp.std())
def match(a,b):
    d=cdist(a,b)
    i,j=linear_sum_assignment(np.where(d<=2,d,1.e6))
    return int((d[i,j]<=2).sum())
x=np.load(q/'perfume6144-analysis.npy').astype(float)
pics={'ref6144':x}
timed=[]
for p in sorted((o/'stills').glob('perfume_glass-*/pending.json')):
    r=json.loads(p.read_text())
    assert r['head']==(o/'revision.txt').read_text().strip()
    png=Path(r['row']['png'])
    assert hashlib.sha256(png.read_bytes()).hexdigest()==r['png_sha256']
    k=p.parent.name.removeprefix('perfume_glass-')
    pics[k]=load(png)
    t=r['row']
    assert t['device'].lower()=='metal'
    m=quality(Image.open(png),Image.fromarray(x.astype('uint8')))
    timed.append(dict(trial=k,spp=t['spp'],warm_ms=t['warm_ms'],trace_ms=t.get('trace_ms'),denoise_ms=t.get('denoise_ms'),psnr=m[0],ssim=m[1],detail=m[2],analysis_only=True))
save('perfume-timing.csv',timed)
rows=[]
for region,(a,b,c,d) in dict(left=(505,304,550,475),right=(710,304,775,475),center=(550,304,710,475),dark619=(619,393,678,462),cap=(505,232,775,304),reflection=(495,525,785,720)).items():
    ref=x[b:d,a:c]
    _,truth,_=peaks(ref)
    _,cy,_=peaks(pics['cycles'][b:d,a:c])
    for k,im in pics.items():
        z=im[b:d,a:c]
        n,pts,s=peaks(z)
        rows.append(dict(region=region,trial=k,strong_pixels=n,peaks=len(pts),matches_cycles_2px=match(cy,pts),matches_ref6144_2px=match(truth,pts),hp_std=s,mae=float(abs(z-ref).mean()),off24=int((np.abs(z-ref).max(-1)>24).sum())))
save('perfume-detail.csv',rows)
z=np.load(q/'classroom384-analysis.npy')
real=[]
for tag in ('cycles_32','neo_32','neo_32joint'):
    p=o/'production/classroom'/(tag+'.png')
    m=quality(Image.open(p),Image.fromarray(z))
    real.append(dict(trial=tag,psnr=m[0],ssim=m[1],detail=m[2],analysis_only=True))
save('classroom384.csv',real)
