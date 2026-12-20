"""Paired image quality on common references. Diagnostics only, without performance data."""
from pathlib import Path
import numpy as np, csv,sys,json,hashlib
from PIL import Image
from scipy.ndimage import gaussian_filter
z=Path(__file__).resolve().parent
o=z.parent
f=z/'scenes'
def rows(p):
    return list(csv.DictReader(p.open())) if p.exists() else []
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,items):
    if not items:return
    with (z/name).open('w') as h:
        w=csv.DictWriter(h,fieldnames=items[0]);w.writeheader();w.writerows(items)
def read(p):return json.loads(p.read_text())
def rgb(p):return np.asarray(Image.open(p).convert('RGB')).astype(float)
sys.path.insert(0,'bench/production')
from score import quality
static=rows(o/'production.csv')
products=rows(o/'products.csv')
linear=rows(o/'linear/energy.csv')
out=[];detail=[]
for r in rows(z/'high.csv'):
    scene=r['scene']
    trial=r['trial']
    prev=None
    if scene=='classroom':
        d=o/'profile/classroom'
        m=read(d/'cost_histogram.json')
        img=d/'cost_histogram.png'
        assert m['diagnostic_only'] and sha(img)==m['png_sha256'] and m['spp']==32 and m['seeds']==[42]
        assert trial=='neo_32'
        old=quality(Image.open(img),Image.open('target/production/classroom/int11/cycles_512r.png'))
        name='R11 histogram only'
    elif scene=='monster':
        x,=[a for a in static if a['scene']==scene and a['trial']==trial]
        old=np.array([float(x[k]) for k in ('psnr','ssim','detail')])
        prev,=[v for v in linear if v['trial']==scene+'64']
        name=trial
    else:
        name=scene+'-fixed640-'+trial.split('-')[-1]
        x,=[a for a in products if a['trial']==name]
        old=np.array([float(x[k]) for k in ('psnr','ssim','edge_db')])
        prev,=[v for v in linear if v['trial']==name]
        im=rgb(f/trial/'perfume_glass_640spp.png')
        ref=rgb(o/'references'/scene/'common.png')
        assert im.shape==ref.shape
        for key,(x,y,u,v) in dict(left=(505,304,550,475),right=(710,304,775,475),dark=(619,393,678,462)).items():
            roi=im[y:v,x:u]
            lum=np.array([.2126,.7152,.0722])
            delta=roi-ref[y:v,x:u]
            detail.append(dict(trial=trial,region=key,strong_pixels=int(((roi@lum)>=200).sum()),mae=abs(delta).mean(),
                residual_low_std=gaussian_filter(delta@lum,4).std(),off24=int((np.abs(delta).max(-1)>24).sum())))
    now=np.array([float(r[k]) for k in ('psnr','ssim','detail')])
    delta=now-old
    out.append(dict(scene=scene,trial=trial,prior=name,old_db=old[0],new_db=now[0],delta_db=delta[0],old_ssim=old[1],
        new_ssim=now[1],delta_ssim=delta[1],old_detail=old[2],new_detail=now[2],delta_detail=delta[2],
        prior_bias_pct=prev['mean_pct'] if prev else '',bias_pct=r['bias_pct'],worst_channel_pct=r['channel_abs_pct'],
        matches_cycles=(r['display_ok']=='True' and r['linear_ok']=='True')))
save('changes.csv',out)
save('detail.csv',detail)
print(len(out),'comparisons,',len(detail),'regions')
