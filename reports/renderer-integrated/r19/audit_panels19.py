"""Recompute every published integer MAE directly from the portable 100% panels."""
from detail_gate19 import *
from PIL import Image
import numpy as np
gates=verified()
with (root/'detail-boxes.csv').open() as f:rows=list(csv.DictReader(f))
tested=0
for (n,variant),t in gates.items():
    with Image.open(root/t['panel']) as panel:
        assert panel.mode=='RGB' and panel.size==(1212,1604)
        names=[z[0] for z in subjects[t['subject']]['boxes']]
        im=np.asarray(panel,dtype=np.int16)
        for z in rows:
            if z['round']!=str(n) or z['variant']!=variant:continue
            j=4*plan['seeds'].index(int(z['seed']))+names.index(z['box'])
            y=132+j*184
            a,b,c,d=[im[y:y+144,x:x+288] for x in [18,314,610,906]]
            assert a.shape==b.shape==c.shape==d.shape==(144,288,3)
            cy=int(np.abs(2*c-a-b).sum(dtype=np.int64))
            neo=int(np.abs(2*d-a-b).sum(dtype=np.int64))
            assert (cy,neo)==(int(z['cy_sum2']),int(z['neo_sum2']))
            assert str(neo<=cy)==z['pass']
            tested+=1
assert tested==len(rows)
print(len(gates),'panels;',tested,'recomputed native crops')
