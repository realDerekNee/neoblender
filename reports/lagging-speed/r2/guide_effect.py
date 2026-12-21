"""Separate actual guide changes from the denoiser's spatial response.

Usage: python -B guide_effect.py <R2 data directory> [mirrorguide]
"""
from pathlib import Path
import csv
import hashlib
import json
import re
import sys

import numpy as np
from PIL import Image
from review_aov import read_aov, read_film, rms

report = Path(__file__).resolve().parent
data = Path(sys.argv[1]).resolve()
seeds = (73, 389, 607)
windows = dict(corner=(355,262,372,285), band=(355,285,372,360),
               center=(275,285,355,360), reflection=(247,262,392,360),
               inside=(309,196,339,231), inner_edge=(359,154,368,194),
               full=(0,0,640,360))


def png(p):
    return np.asarray(Image.open(p).convert('RGB'), float)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check(path, seed):
    request = json.loads((path/'request.json').read_text())
    info = json.loads((path/'stats.json').read_text())
    log = (path/'log').read_text()
    assert request['flags']['MTL_DEBUG_LAYER'] == 1 and 'Metal API Validation Enabled' in log
    assert info['output'] == digest(next(path.glob('*.f32')))
    assert info['ref'] == digest(data/'perfume_glass-small.npy')
    assert info['denoiser'] == 'oidn-quality-metal' and info['device'] == 'metal'
    assert info['seed'] == seed and info['spp'] == 192
    assert not re.search('Metal retry|kIOGPU|GPU Hang|CPU fallback|MTLCommandBufferError|MTLDebug.*error', log, re.I)
    return info


def measure(batch, first, second):
    comparisons = []
    for seed in seeds:
        p, q = (data/batch/'p'/f'{name}-{seed}' for name in (first,second))
        left, right = check(p,seed), check(q,seed)
        assert left['active'] == right['active']
        a,b = read_aov(p), read_aov(q)
        assert a[0].astype('<f4').tobytes() == b[0].astype('<f4').tobytes()
        assert np.isfinite(a).all() and np.isfinite(b).all()
        x,y = read_film(p), read_film(q)
        u,v = (png(next(folder.glob('*.png'))) for folder in (p,q))
        raw_digest = hashlib.sha256(a[0].astype('<f4').tobytes()).hexdigest()
        for name,(l,t,r,d) in windows.items():
            sl = np.s_[t:d,l:r]
            normals = [np.linalg.norm(buf[2][sl], axis=-1) for buf in (a,b)]
            changed = [(one[sl] != two[sl]).any(-1) for one,two in zip(a[1:],b[1:])]
            altered = changed[0] | changed[1]
            error_a = abs(u[sl]-display[sl])
            error_b = abs(v[sl]-display[sl])
            comparisons.append(dict(batch=batch,seed=seed,window=name,before=first,after=second,
                pixels=altered.size,guide_changes=altered.sum(),albedo_changes=changed[0].sum(),
                normal_changes=changed[1].sum(),normal_nonzero_a=(normals[0]>0).sum(),
                normal_nonzero_b=(normals[1]>0).sum(),albedo_rms=rms(a[1][sl]-b[1][sl]),
                normal_rms=rms(a[2][sl]-b[2][sl]),filtered_difference=rms(x[sl]-y[sl]),
                raw_rmse=rms(a[0][sl]-ref[sl]),a_rmse=rms(x[sl]-ref[sl]),b_rmse=rms(y[sl]-ref[sl]),
                a_mae=error_a.mean(),b_mae=error_b.mean(),a_off24=(error_a.max(-1)>24).sum(),
                b_off24=(error_b.max(-1)>24).sum(),raw_sha=raw_digest,
                a_sha=left['output'],b_sha=right['output']))
    for window in windows:
        group = [r for r in comparisons if r['window']==window]
        percent = 100 * sum(r['guide_changes'] for r in group) / sum(r['pixels'] for r in group)
        print(batch,window,'changes%',round(percent,5),
              *(round(np.mean([r[k] for r in group]),5) for k in
                ('a_mae','b_mae','a_off24','b_off24')),
              *(round(rms(np.array([r[k] for r in group])),6) for k in
                ('raw_rmse','a_rmse','b_rmse','filtered_difference')))
    return comparisons


ref = np.load(data/'perfume_glass-small.npy')
display = png(data/'mixed/p/display/ref8192.png')
rows = measure('pairedguide','full','integrated')
if sys.argv[2:] == ['mirrorguide']:
    rows.extend(measure('mirrorguide','lazy','reflect'))
with (report/'guide-effect.csv').open('w', newline='') as stream:
    writer = csv.DictWriter(stream,fieldnames=rows[0].keys(),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
