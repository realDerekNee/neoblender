"""Independent RGBA diagnostics for every mismatched serial versus two-slot pair."""
from pathlib import Path
from PIL import Image
import numpy as np,csv,sys
p=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent
pairs=[]
for a in sorted(p.glob('*/*_serial.png')):
    b=a.with_name(a.name.replace('_serial.png','_batch.png'))
    if not b.exists():continue
    s,t=[np.asarray(Image.open(x).convert('RGBA')).astype(float) for x in (a,b)]
    assert s.shape==t.shape
    d=np.abs(t-s);sel=d.max(2)>0
    y,x=np.where(sel)
    if not len(x):continue
    j,i,c=np.unravel_index(d.argmax(),d.shape)
    pairs.append(dict(run=a.parent.name,frame=a.stem[:-7],pixels=len(x),width=s.shape[1],height=s.shape[0],
        bbox_inclusive=f'{x.min()} {y.min()} {x.max()} {y.max()}',x=i,y=j,channel=int(c),maximum=d.max(),
        serial_rgba=str(s[j,i].astype(int).tolist()),batch_rgba=str(t[j,i].astype(int).tolist()),
        rgba_db=-10*np.log10((d**2).mean()/255**2),absolute_mean=d.mean(),over24=(d.max(2)>24).sum()))
if pairs:
    with (p/'differences.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=pairs[0]);w.writeheader();w.writerows(pairs)
print('non-identical pairs',len(pairs))
