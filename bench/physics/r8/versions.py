"""Change only the two reference seed buffers for each fixed R6/R7 Metal output."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

bench, captures, other, dest = map(Path,sys.argv[1:])
sys.path.insert(0, str(bench.resolve() / 'bench/material_nodes'))
from gates import assess

rows = []
for kind in ('cases','expanded'):
    for scene in sorted((captures/kind).glob('*/scene.json')):
        d = scene.parent
        row = dict(case=d.name)
        for ref,version in ((d,'5.3.0'), (other/kind/d.name,'5.2.3')):
            meta = json.loads((ref/'reference.json').read_text())
            assert meta['version'].startswith(version) and meta['seeds']==[42,83] and meta['spp']==64
            pair = [np.load(ref/f'cycles{s}.npy') for s in meta['seeds']]
            for tag in ('r6','shipped'):
                aov = np.fromfile(d/f'{tag}-neo-0.aov','<f4',offset=8).reshape(3,*pair[0].shape)[0]
                label = tag + '_' + version.replace('.','')
                result = assess(*pair,aov)
                row[label] = result['ratio']
                row[label+'_pass'] = result['passed']
        rows.append(row)
assert len(rows)==89
for col in [k for k in rows[0] if k.endswith('_pass')]:
    print(col,sum(r[col] for r in rows))
print('changed', [r['case'] for r in rows if r['r6_530_pass'] != r['r6_523_pass']])
with dest.open('w') as f:
    w = csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
