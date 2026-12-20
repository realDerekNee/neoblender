"""Compare the actual recorded images at 2:1 without interpolation. No renderer calls."""
import sys,json,csv,hashlib,subprocess as sp
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
q=Path(__file__).resolve().parent
o=q.parent
sys.path.insert(0,'bench/integrated')
from stills import reference,digest
from scene_profile import flag,from_file
s='perfume_glass'
paths={'reference':reference(o/'stills',s)}
for path in sorted((o/'stills').glob(s+'-*/result.json')):
    r=json.loads(path.read_text())
    key=path.parent.name.removeprefix(s+'-')
    png=Path(r['row']['png'])
    assert r['head']==(o/'revision.txt').read_text().strip()
    assert r['ref_sha256']==digest(paths['reference']) and digest(png)==r['png_sha256']
    if key=='cycles':reference(o/'stills',s,r['row'])
    else:
        assert r['row']['denoiser']=='oidn-quality-metal' and r['flags']['NB_SCENE_TRANSPORT']==flag(from_file(o,s))
    paths[key]=png
def load(p):return np.asarray(Image.open(p).convert('RGB'),dtype=np.float64)
images={k:load(p) for k,p in paths.items()}
def peaks(z):
    y=z@np.array([.2126,.7152,.0722])
    hp=y-gaussian_filter(y,1.1)
    pts=np.argwhere((hp>=45)&(hp==maximum_filter(hp,size=3)))
    return int((y>=200).sum()),pts,float(hp.std())
def match(a,b):
    d=cdist(a,b)
    i,j=linear_sum_assignment(np.where(d<=2,d,1.e6))
    return int((d[i,j]<=2).sum())
rows=[]
for roi,(x,y,u,v) in dict(left=(505,304,550,475),right=(710,304,775,475),center=(550,304,710,475),dark=(619,393,678,462),cap=(505,232,775,304),reflection=(495,525,785,720)).items():
    crops={k:a[y:v,x:u] for k,a in images.items()}
    truth=peaks(crops['reference'])[1]
    cy=peaks(crops['cycles'])[1]
    for name,z in crops.items():
        count,spots,sd=peaks(z)
        delta=z-crops['reference']
        residual=delta@np.array([.2126,.7152,.0722])
        rows.append(dict(region=roi,trial=name,strong_pixels=count,peaks=len(spots),matched_control=match(cy,spots),matched_reference=match(truth,spots),hp_std=sd,mae=np.abs(delta).mean(),residual_low_std=gaussian_filter(residual,4).std(),off24=int((np.abs(delta).max(-1)>24).sum())))
with (q/'detail.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
for key in paths:
    if key in ('cycles','reference'):continue
    target=q/f'paired-{key}.png'
    if not target.exists():
        op=';'.join(f'[{i}:v]format=rgb24,crop=300:496:490:224,scale=600:992:flags=neighbor,format=rgb24[p{i}]' for i in range(2))+';[p0][p1]hstack=inputs=2'
        sp.run(['ffmpeg','-v','error','-n','-filter_complex_threads','1','-hwaccel','none','-i',paths['cycles'],'-hwaccel','none','-i',paths[key],'-filter_complex',op,'-frames:v','1','-threads','1',target],check=True,timeout=10)
    t=np.hstack([images[k][224:720,490:790] for k in ('cycles',key)])
    assert np.array_equal(load(target),t.repeat(2,0).repeat(2,1))
    print(key,digest(target))
