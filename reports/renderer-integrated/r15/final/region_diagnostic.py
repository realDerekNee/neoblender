"""Local bias in a fixed crop is diagnostic only. Does not certify or adjust any measurements."""
import hashlib, csv,json
from pathlib import Path
import numpy as np
from PIL import Image
d=Path(__file__).resolve().parent
root=d/'stills/perfume_glass'
def sha(p):
    with p.open('rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()
def read(p):return json.loads(p.read_text())
screen=read(d/'lease-perfume_glass.json')
region=d/'bottle'
region.mkdir(exist_ok=True)
assert screen['head']==read(d/'registry.json')['head'] and screen['exclusive']
assert ' RETURN perfume_glass 0' in (d/'queue.log').read_text()
ref=d.parents[1]/'r11/references/perfume_glass/common.npy'
truth=np.load(ref,allow_pickle=False).astype(float)
assert truth.shape==(720,1280,3)
linear=sha(ref)
patches={'dark':(619,393,678,462),'right':(710,304,775,475),'reflection':(495,525,785,720)}
rows=[]
for p in (root/'cycles',*sorted(root.glob('auto*'))):
    if not (p/'record.json').is_file():continue
    a=read(p/'record.json')
    raw,=p.glob('*.f32')
    assert a['head']==screen['head'] and a['owner']==screen['owner'] and a['reference']==linear
    assert sha(raw)==a['raw']
    rgb=np.fromfile(raw,dtype='<f4').reshape(truth.shape).astype(float)
    pic=Path(a['row']['png']);assert sha(pic)==a['display']
    disp=np.asarray(Image.open(pic).convert('RGB'),dtype=float)
    for k,(x1,y1,x2,y2) in patches.items():
        px=rgb[y1:y2,x1:x2]
        gt=truth[y1:y2,x1:x2]
        arr=disp[y1:y2,x1:x2]
        dx=arr[:,1:]-arr[:,:-1];dy=arr[1:]-arr[:-1]
        rows.append(dict(name=p.name,cap=a['cap'],seed=a['seed'],region=k,eligible=False,
            linear_mean=px.mean(),reference_mean=gt.mean(),local_bias_pct=100*(px.mean()/gt.mean()-1),
            rmse_linear=np.sqrt(np.square(px-gt).mean()),mean_edge_digital=(np.abs(dx).mean()+np.abs(dy).mean())/2,
            raw=a['raw'],ref=linear))
with (region/'regions.csv').open('w') as f:
    out=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
    out.writeheader();out.writerows(rows)
for row in rows:
    if row['region']=='dark':
        print(row['name'],*[round(row[k],5) for k in ('linear_mean','reference_mean','local_bias_pct','rmse_linear','mean_edge_digital')])
