"""Read the raw Linear Rec.709 buffers from cycles.py, compare.py and probe.py."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

root = Path(sys.argv[1])
old = Path(sys.argv[2])
out = Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)


def ref(case='base', part='Combined', seed=None):
    seeds = [seed] if seed else [42, 83]
    return np.mean([np.fromfile(root / 'ref64' / case / f'{s}.exr.{part}.f32', '<f4')
                   .reshape(128, 228, 3).astype(float) for s in seeds], 0)


def neo(case='base', tag='r7'):
    f = old if (case, tag) == ('base', 'r7') else root / 'neo64' / case / f'{tag}-0.aov'
    assert tuple(np.fromfile(f, '<u4', count=2)) == (228, 128)
    x = np.fromfile(f, '<f4', offset=8).reshape(3, 128, 228, 3)[0].astype(float)
    assert np.isfinite(x).all()
    return x


def write(name, fields, rows):
    with (out / name).open('w') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(fields.split())
        w.writerows(rows)


# Product passes reconstructed from color and lighting include a finite-sample
# covariance term. Preserve this residual rather than allocating it to a lobe.
full = ref()
cy = [ref('base', 'Emission') + ref('base', 'Environment')]
for b in ('Direct', 'Indirect'):
    cy.append(sum(ref('base', k + ' ' + b) * ref('base', k + ' Color')
                  for k in ('Diffuse', 'Glossy', 'Transmission')))
cy.extend([ref('base', 'Volume Direct'), ref('base', 'Volume Indirect')])
raw = neo()
s = neo(tag='split1')
assert abs(raw.mean() - s.sum(2).mean()) < 1e-5
rows = []
def add(label, a, b):
    rows.append([label, a.mean(), b.mean(), b.mean() - a.mean()])

add('all', full, raw)
add('surface_direct_and_visible', cy[0] + cy[1], s[:,:,0])
add('surface_indirect', cy[2], s[:,:,1])
add('volume', cy[3] + cy[4], s[:,:,2])
add('reconstruction_residual', full - sum(cy), raw.mean(2) - s.sum(2))
if (root / 'neo64/base/split3-0.aov').exists():
    t = neo(tag='split3')
    assert abs(s[:,:,2].mean() - t[:,:,1:].sum(2).mean()) < 1e-5
    add('visible', cy[0], t[:,:,0])
    add('volume_direct', cy[3], t[:,:,1])
    add('volume_indirect', cy[4], t[:,:,2])
for k in ('dry', 'direct', 'single', 'nolamps', 'dry-nolamps', 'dry-spots', 'dry-points',
          'dry-noshadow', 'dry-black', 'black'):
    if (root / 'neo64' / k / 'r7-0.aov').exists():
        add(k, ref(k), neo(k))
if (root / 'neo64/opaque/split2-0.aov').exists():
    add('transparent_shadow_delta', full - ref('opaque'), raw - neo('opaque','split2'))
write('components.csv', 'case cycles neo neo_minus_cycles', rows)
checks = []
for c in ('dry', 'base'):
    for seed in (42, 83):
        black = 'dry-black' if c == 'dry' else 'black'
        delta = np.abs(ref(c, seed=seed) - ref(black, seed=seed))
        checks.append([c, seed, delta.mean(), delta.max()])
        assert delta.mean() < 1e-6
write('eevee_control.csv', 'case seed mean_absolute_difference max_absolute_difference', checks)

idx = ref('dry-index', 'Material Index', 42)[:,:,0].astype(int)
names = json.loads((root / 'ref64/dry-index/index.json').read_text())
audit = json.loads((old.parent / 'audit.json').read_text())
rows = []
for case in ('direct', 'dry', 'base'):
    a, x = ref(case), neo(case)
    for i in np.unique(idx):
        mask = idx == i
        r = a[mask].sum() / a.size
        b = x[mask].sum() / x.size
        rows.append([case, names[i], audit.get(names[i], {}).get('reason', ''), mask.sum(), r, b, b-r])
write('primary_material.csv', 'case material fallback count cycles neo delta', rows)
