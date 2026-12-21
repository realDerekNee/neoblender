"""Describe coherent edge contrast on the registered native crops. This is not an acceptance criterion."""
from detail_gate19 import *
from PIL import Image
import numpy as np
import statistics
states=verified()
with (root/'detail-boxes.csv').open() as f:rows=list(csv.DictReader(f))
summary=[]
for (rnd,variant),t in states.items():
    with Image.open(root/t['panel']) as im:
        for data in rows:
            if int(data['round'])!=rnd or data['variant']!=variant:continue
            names=[z[0] for z in subjects[t['subject']]['boxes']]
            j=4*plan['seeds'].index(int(data['seed']))+names.index(data['box'])
            y=132+j*184
            def grad(x):
                rgb=np.asarray(im.crop((x,y,x+288,y+144)),dtype=np.float64)
                luma=rgb[:,:,0]*0.2126+rgb[:,:,1]*0.7152+rgb[:,:,2]*0.0722
                return np.stack((luma[1:,1:]-luma[1:,:-1],luma[1:,1:]-luma[:-1,1:]),axis=0)
            a,b,c,d=[grad(x) for x in [18,314,610,906]]
            def dot(x,z):return float((x*z).mean())
            strength=dot(a,b)
            assert math.isfinite(strength)
            def slope(x):return dot(x,0.5*(a+b))/strength if strength>0 else ''
            summary.append(dict(round=rnd,variant=variant,seed=data['seed'],region=data['box'],ref_dot=strength,cy=slope(c),neo=slope(d)))
with (root/'contrast.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(summary[0]),lineterminator='\n')
    w.writeheader();w.writerows(summary)
for row in summary:
    if row['round']==19 and row['variant'] in ('scanlands','loneC','barcaC','raceC'):
        print(row['variant'],row['seed'],row['region'],*[round(row[k],3) if isinstance(row[k],float) else 'n/a' for k in ['ref_dot','cy','neo']])
