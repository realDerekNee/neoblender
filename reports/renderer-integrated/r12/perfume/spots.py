"""Recheck R1 isolated sites against the common 8192-sample linear image."""
import csv,hashlib,json
from pathlib import Path
import numpy as np
from scipy.ndimage import median_filter, convolve, maximum_filter
from scipy.spatial.distance import cdist
from PIL import Image
q=Path(__file__).resolve().parent
o=q.parent
ref=np.load(o/'references/perfume_glass/common.npy').astype(float)
def features(a):
    y=a.mean(axis=-1)
    m=(y>8*median_filter(y,size=3))&(y>2*y.mean())&(y>1e-4)
    iso=m&(convolve(m.astype(int),np.ones((3,3),int),mode="constant")==1)
    return y,iso
def write(name,rows):
    if not rows:return
    with (q/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
R,sites=features(ref)
ymax=maximum_filter(R,size=5)
D=[];roll=[];support={}
items=[r for r in csv.DictReader((o/'linear/energy.csv').open()) if r['scene']=='perfume_glass']
assert len(items)==3
for r in items:
    name=r['trial'];seed=name.split('-')[-1]
    p=Path('.integrate/r12-cross/linear')/(name+'.f32')
    assert hashlib.sha256(p.read_bytes()).hexdigest()==r['linear_sha256']
    a=np.fromfile(p,'<f4').reshape(ref.shape).astype(float)
    assert abs((a.mean()/ref.mean()-1)*100-float(r['mean_pct']))<1e-7
    y,sp=features(a)
    assert sp.sum()==int(r['isolated'])
    pts=np.argwhere(sp);support[seed]=set(map(tuple,pts))
    dist=cdist(pts,np.argwhere(sites)).min(1) if sites.any() else np.full(len(pts),np.inf)
    for (v,u),d in zip(pts,dist):
        D.append(dict(seed=seed,x=u,y=v,linear=y[v,u],ref=R[v,u],ref_peak_5x5=ymax[v,u],ref_iso_dist=d))
    roll.append(dict(seed=seed,isolated=len(pts),reference_isolated=sites.sum(),exact=sites[sp].sum(),near2=(dist<=2).sum(),
        near_peak_at_least_half=(ymax[sp]>=y[sp]*.5).sum(),worst_ratio_to_local_peak=(y[sp]/ymax[sp]).max() if sp.any() else 0))
for v in D:v['seeds_exact']=sum((v['y'],v['x']) in z for z in support.values())
write('spots.csv',D);write('spots-summary.csv',roll)
print('reference sites',np.argwhere(sites).shape[0], 'unique',len(set.union(*support.values())),'persistent',len(set.intersection(*support.values())))
print('3-seed overlap with reference',sum(sites[v,u] for v,u in set.intersection(*support.values())))
