"""Sensitivity check only. No changes to the preregistered display gate."""
from detail_gate19 import *
from PIL import Image
import numpy as np
results=verified()
stats=[]
def rgb(f):return np.asarray(Image.open(f).convert('RGB'),dtype=np.int16)
with (root/'detail-boxes.csv').open() as f:records=list(csv.DictReader(f))
for key,receipt in [('loneC','meanLone'),('barcaC','meanBarca')]:
    folder=root/'evidence'/receipt
    x=read(folder/'display.json')
    assert not read(folder/'manifest.json')['rc']
    assert x['png_sha256']==sha(folder/'mean.png') and x['control_max']==0
    assert x['sha']==sha(root/'linear_display19.py') and x['scene']==key
    linear=rgb(folder/'mean.png')
    for row in records:
        if row['subject']!=key:continue
        assert row['reference']==x['linear_sha256']
        t=results[int(row['round']),row['variant']]
        i=4*plan['seeds'].index(int(row['seed']))+[b[0] for b in subjects[key]['boxes']].index(row['box'])
        b=132+i*184
        with Image.open(root/t['panel']) as im:
            c,d=[np.asarray(im.crop((x0,b,x0+288,b+144)),dtype=np.int16) for x0 in (610,906)]
        left,y=int(row['x']),int(row['y'])
        target=linear[y:y+144,left:left+288]
        error=lambda buf:int(np.abs(buf-target).sum(dtype=np.int64))
        a,e=error(c),error(d)
        stats.append(dict(version=row['round'],variant=row['variant'],seed=row['seed'],region=row['box'],cy=a/target.size,
                          neo=e/target.size,delta=(e-a)/target.size,passes=e<=a,changed=str(e<=a)!=row['pass'],ref=x['png_sha256']))
with (root/'linear-display.csv').open('w') as f:
    wr=csv.DictWriter(f,fieldnames=list(stats[0]),lineterminator='\n')
    wr.writeheader();wr.writerows(stats)
print(len(stats),'observations,',sum(t['changed'] for t in stats),'changes')
for key in sorted({(t['version'],t['variant']) for t in stats}):
    use=[t for t in stats if (t['version'],t['variant'])==key]
    print(*key,sum(v['passes'] for v in use),len(use),round(max(z['delta'] for z in use),4))
