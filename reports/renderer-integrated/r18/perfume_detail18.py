"""R13 native pixel metrics, unmodified windows and peak thresholds. Offline only."""
from pathlib import Path
import csv,json,hashlib,shutil
r=Path(__file__).resolve().parent
def read(f):return json.loads(f.read_text())
def write(d,f):f.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def table(rows,f):
    with f.open('w') as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
q={'perfumeC':read(r/'evidence/perfumeC/manifest.json')}
assert q['perfumeC']['rc']==0 and shutil.disk_usage(r).free>4*2**30
good={q['perfumeC']['owner']:'perfumeC'}

from PIL import Image
import numpy as np,shutil
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
assert shutil.disk_usage(r).free>731*2**20
chart=read(r/'perfume-window.json')
assert good[chart['owner']]=='perfumeC'
paths={'reference':r.parent/'r11/references/perfume_glass/common.png'}
assert sha(paths['reference'])==chart['ref']
for name in ('cycles','bounded-320-365','bounded-320-2027','bounded-320-7919'):
    z=read(r/'evidence/perfumeC/batch'/name/'record.json')
    paths[name]=r/'evidence/perfumeC/batch'/name/Path(z['row']['png']).name
    assert z['owner']==chart['owner'] and z['display']==sha(paths[name])
    if name!='cycles':
        pair=chart['pairs'][str(z['seed'])]
        assert z['display']==pair['right'] and sha(paths['cycles'])==pair['left']
        assert sha(r/f"perfume-pair-{z['seed']}.png")==pair['sha']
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

table(rows,r/'perfume-detail.csv')
for row in rows:
    print(row['region'],row['trial'],row['strong_pixels'],row['peaks'],row['matched_reference'],round(row['mae'],3),row['off24'])

# Post-inspection localization only. These four tiles partition the prior reflection window.
reflection_parts={'top':(495,525,785,570),'left':(495,570,550,720),
                  'center':(550,570,710,720),'right':(710,570,785,720)}
diag=[]
for name,z in images.items():
    if name=='reference':continue
    for part,(x,y,u,v) in reflection_parts.items():
        delta=np.abs(z[y:v,x:u]-images['reference'][y:v,x:u])
        diag.append(dict(trial=name,part=part,x=x,y=y,u=u,v=v,pixels=(v-y)*(u-x),
                         mae=float(delta.mean()),off24=int((delta.max(-1)>24).sum())))
    group=[z for z in diag if z['trial']==name]
    full,=[row for row in rows if row['region']=='reflection' and row['trial']==name]
    assert sum(t['pixels'] for t in group)==290*195
    assert sum(t['off24'] for t in group)==full['off24']
    assert abs(sum(t['mae']*t['pixels'] for t in group)/(290*195)-full['mae'])<1e-9
table(diag,r/'perfume-reflection-parts.csv')
