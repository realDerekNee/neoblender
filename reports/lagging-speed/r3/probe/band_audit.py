"""Audit between-seed and common residuals. Use original RGB, no rerender or resampling."""
import csv
import hashlib
from pathlib import Path
import sys

import numpy as np

base=Path(sys.argv[1])
out=Path(__file__).resolve().parents[1]
path=base/'perfume_glass-small.npy'
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
reference=digest(path)
ref=np.load(path,allow_pickle=False).astype(float)
assert ref.shape==(360,640,3)
def read(name):
    with (out/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))
frames={r['run']:r for r in read('frames') if r['batch']=='color' and r['code']=='p'}
items=[r for r in read('color-parts') if r['region']=='band']
assert len(items)==len(frames)==37
assert {(int(r['x']),int(r['y']),int(r['u']),int(r['v'])) for r in items}=={(355,285,372,360)}
residuals={}
for row in items:
    run=row['name']
    meta=frames[run]
    assert meta['arm']==row['arm'] and meta['seed']==row['seed']
    p,=(base/'color'/'p'/run).glob("*.f32")
    assert meta['reference_sha']==reference and digest(p)==meta['linear_sha']==row['linear']
    rgb=np.fromfile(p,dtype='<f4').reshape(ref.shape).astype(float)
    err=(rgb-ref)[285:,355:372]
    assert abs(np.sqrt(np.mean(err*err))-float(row['rmse']))<1.e-10
    key=(row['arm'],row['seed'])
    if key in residuals:
        assert np.array_equal(residuals[key],err)
    else:
        residuals[key]=err
assert len(residuals)==19
rows=[]
for arm in ('A','B','C','D','E','F','Cycles'):
    seeds=sorted(s for a,s in residuals if a==arm)
    arr=np.stack([residuals[arm,s] for s in seeds])
    assert len(seeds)==(1 if arm=='Cycles' else 3)
    mean=arr.mean(0)
    var=((arr-mean)**2).mean(0)
    total=(arr*arr).mean(0)
    np.testing.assert_allclose(mean**2+var,total,atol=1.e-12)
    def share(x):
        return (x*x).sum()/(arr*arr).sum()*len(arr)
    def stats(r):
        cols=(r*r).sum((0,2))
        k=int(np.argmax(cols))
        return dict(rmse=np.sqrt((r*r).mean()),top_col=355+k,top_fraction=cols[k]/cols.sum(),
                    start_fraction=cols[0]/cols.sum(),first_rmse=np.sqrt((r[:,0]**2).mean()),
                    rest_rmse=np.sqrt((r[:,1:]**2).mean()))
    vals=dict(mean_seed_mse=total.mean(),common=share(mean) if len(arr)>1 else '',
              variable=var.sum()/total.sum() if len(arr)>1 else '')
    for seed,delta in zip(seeds,arr):
        rows.append(dict(arm=arm,seed=seed,**stats(delta),**vals))
    print(arm,'rms',round(np.sqrt(total.mean()),6),'share',round(total[:,0].sum()/total.sum(),5),
          'common',round(share(mean),5) if len(arr)>1 else 'n/a')
with (out/'band-seeds.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)

# Counter run is a different executable and sample count. Report independently.
import json
from signals import read as read_layers
luma=np.array([.2126,.7152,.0722])
layers={}
for folder in sorted((base/'signals'/'p').glob('*-meterb')):
    meta=json.loads((folder/'stats.json').read_text())
    assert meta['diagnostic'] and meta['spp']==320 and meta['ref']==reference
    film,=folder.glob('*.f32')
    assert digest(film)==meta['output']
    count,se,mu,raw,rgb,*_=read_layers(folder)
    assert np.all(count[285:,355:372]==320)
    layers[str(meta['seed'])]=(raw,rgb,se)
assert set(layers)=={'73','389','607'}
cols=[]
for x in range(355,372):
    key=np.s_[285:,x]
    truth=ref[key]
    high=np.stack([residuals['F',s][:,x-355] for s in layers])
    raw,filtered,se=[np.stack([v[i][key] for v in layers.values()]) for i in range(3)]
    row=dict(x=x,ref_y=(truth@luma).mean(),raw320_y=(raw@luma).mean(),
             out320_y=(filtered@luma).mean(),outF_y=((high+truth)@luma).mean(),
             raw320_se=se.mean(),raw320_rmse=np.sqrt(((raw-truth)**2).mean()),
             out320_rmse=np.sqrt(((filtered-truth)**2).mean()),outF_rmse=np.sqrt((high**2).mean()),
             F_r=high[...,0].mean(),F_g=high[...,1].mean(),F_b=high[...,2].mean())
    cols.append(row)
with (out/'band-columns.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(cols[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(cols)
