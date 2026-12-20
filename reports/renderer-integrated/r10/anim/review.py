"""Compare the retained RGBA buffers with the actual criterion in core_animation_audit."""
from pathlib import Path
import numpy as np, math, csv, hashlib
from PIL import Image
here=Path(__file__).resolve().parent
data=[]
for p in sorted((here/'native').glob('*_serial.png')):
    tag=p.name.removesuffix('_serial.png')
    other=p.with_name(tag+'_batch.png')
    def read(q):
        return np.array(Image.open(q).convert('RGBA'),dtype=np.int32)
    a=read(p)
    b=read(other)
    assert a.shape==b.shape
    diff=np.abs(a-b)
    psnr=-10*math.log10(max(float(np.mean(diff.astype(float)**2))/255**2,1e-16))
    Y,X=np.where(diff.max(-1)>0)
    y,x=np.unravel_index(np.argmax(diff.max(-1)),diff.shape[:2])
    row=dict(tag=tag,width=a.shape[1],height=a.shape[0],psnr=psnr,changed=len(X),alpha_changed=int((diff[:,:,3]!=0).sum()),over4=int((diff.max(-1)>4).sum()),over16=int((diff.max(-1)>16).sum()),maximum=int(diff.max()),peak_x=int(x) if len(X) else '',peak_y=int(y) if len(X) else '',peak_serial=list(map(int,a[y,x])) if len(X) else '',peak_batch=list(map(int,b[y,x])) if len(X) else '',bounds=[int(X.min()), int(Y.min()), int(X.max()),int(Y.max())] if len(X) else [],serial_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),batch_sha256=hashlib.sha256(other.read_bytes()).hexdigest())
    data.append(row)
with (here/'pairs.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=data[0].keys(),lineterminator='\n')
    w.writeheader()
    w.writerows(data)
bad,=[r for r in data if r['psnr']<=55]
assert bad['tag']=='glass_false_11' and abs(bad['psnr']-53.5485317101881)<1e-7
print(str(bad)[:323])
