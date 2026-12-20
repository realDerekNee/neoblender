"""A fog path can scatter even when neither diffuse nor glossy bounces are allowed."""
from pathlib import Path
import csv, json, sys
import numpy as np

root = Path(sys.argv[1])
root.mkdir(exist_ok=True, parents=True)
if len(sys.argv) == 2:
    spec = json.loads((root.parent / 'profile/plan.json').read_text())
    spec['cases'] = {k: v for k, v in spec['cases'].items() if k.startswith('scatter')}
    for case in spec['cases'].values():
        case['cycles'].update(diffuse_bounces=0, glossy_bounces=0)
    (root / 'plan.json').write_text(json.dumps(spec))
else:
    writer = csv.writer(sys.stdout)
    writer.writerow(['bounces', *sys.argv[2:]])
    for i, count in enumerate((0, 1, 3)):
        values = []
        for folder in sys.argv[2:]:
            a = np.fromfile(root / folder / f'scatter{i}.f32', '<f4')
            assert a.size == 24 * 16 * 3 and np.isfinite(a).all()
            values.append(float(a.mean()))
        writer.writerow([count, *values])
        assert abs(values[-1] - values[-2]) < 1e-5
