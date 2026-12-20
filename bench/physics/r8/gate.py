"""Assess raw unclipped d110 output at matched budget with the material line's gate."""
import csv
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(sys.argv[1]).resolve() / "bench/material_nodes"))
from gates import assess

root = Path(sys.argv[2])
out = Path(sys.argv[3])
rows = []
for job in sys.argv[4:]:
    spp, name, stem, count = job.split(':')
    a, b = (np.fromfile(root / f'ref{spp}/base/{seed}.exr.Combined.f32', '<f4')
            .reshape(128, 228, 3).astype(float) for seed in (42, 83))
    frames = []
    for i in range(int(count)):
        p = Path(f'{stem}-{i}.aov')
        assert tuple(np.fromfile(p, '<u4', count=2)) == (228, 128)
        x = np.fromfile(p, '<f4', offset=8).reshape(3, 128, 228, 3)[0].astype(float)
        frames.append(x)
    for i, x in enumerate(frames + ([np.mean(frames, 0)] if len(frames)>1 else [])):
        g=assess(a,b,x)
        ref=(a+b)/2
        trim=lambda img:np.sort(img.mean(axis=2).ravel())[:-29].mean()
        rows.append(dict(tag=name,spp=spp,run=i if i<len(frames) else "average",
                         cycles=ref.mean(),neo=x.mean(),trimmed_pct=100*(trim(x)/trim(ref)-1),
                         nrmse_pct=100*np.linalg.norm(x-ref)/np.linalg.norm(ref),
                         **g,within_both=g['passed'] and g['local_diagnostic']))
with out.open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
