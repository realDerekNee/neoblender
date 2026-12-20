"""Reduce the two-seed Cycles controls with fixed linear AOV regions."""
import csv
from pathlib import Path
import sys
import json
import numpy as np

root, out = map(Path, sys.argv[1:3])
mask = np.fromfile(root/'ref64/dry-index/42.exr.Material Index.f32','<f4').reshape(128,228,3)[:,:,0]
names = json.loads((root/'ref64/dry-index/index.json').read_text())
glass = mask == names.index('Material.003')
assert glass.sum() == 433
rows = []
for n, scenarios in [
        (128, 'dry-nohit absorb-thin-nohit dry-onebright absorb-thin-onebright absorb-thin-ptonly absorb-thin-ptoff absorb-thin-mlonly absorb-thin-mtonly absorb-thin-min30 absorb-thin-mt1 absorb-thin-min2 absorb-thin-nosteps absorb-thin-nolimits'),
        (256, 'min1 min2 absorb-thin absorb-thin-min1'),
        (512, 'dry base mt1 distance absorb')]:
    for case in scenarios.split():
        def get(part):
            return np.mean([np.fromfile(root / f'ref{n}/{case}/{s}.exr.{part}.f32', '<f4')
                            .reshape(128,228,3).astype(float) for s in (42,83)],0)
        a = get('Combined')
        direct = sum(get(k+' Direct')*get(k+' Color') for k in ['Diffuse','Glossy','Transmission'])
        indirect = a - direct - get('Volume Direct') - get('Volume Indirect') - get('Emission') - get('Environment')
        rows.append(dict(spp=n,case=case,rgb_mean=a.mean(),wood_red=direct[37:46,15:19,0].mean(),
                         frame_red=direct[10:19,122:125,0].mean(),glass_green=a[glass,1].mean(),
                         glass_indirect_green=indirect[glass,1].mean()))
with out.open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
