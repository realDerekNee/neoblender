"""Score every frame, seed and engine against the same disjoint Cycles pair."""
from statistics import median
import math

import numpy as np
from scipy.ndimage import median_filter, convolve

from blind import LIMITS


def norm(x):
    return float(np.sqrt(np.mean(x**2)))


def grid(frame):
    # Also works for the small dry run with uneven tile sizes.
    return np.array([part.mean((0,1)) for row in np.array_split(frame,4)
                     for part in np.array_split(row,4,axis=1)])


def isolated(frame):
    y = frame.mean(-1)
    high = (y > 8*median_filter(y, size=3)) & (y > 2*y.mean()) & (y > 1e-4)
    return int((high & (convolve(high.astype(int),np.ones((3,3),int),mode='constant')==1)).sum())


def frame_metrics(x, off, a, b, prev=None):
    ref = (a+b)/2
    if not all(z.shape==ref.shape and np.isfinite(z).all() and z.mean()>0
               for z in (x, off, a, b)):
        raise ValueError('Nonfinite, empty or unpaired film')
    base = ref.mean()
    local = grid(ref)
    lum = ref.mean(-1)
    # Equal population, with stable tie breaking on flat images.
    dark = np.argsort(lum,axis=None,kind='stable')[:lum.size//4]
    err = (x-ref).reshape(-1,3)[dark]
    values = dict(
        energy=float(x.mean()/base-1),
        channel=float(np.max(np.abs((x-ref).mean((0,1)))/np.maximum(ref.mean((0,1)),.01*base))),
        tile=float(np.max(abs(grid(x)-local)/np.maximum(local,.05*base))),
        dark=float(abs(err.mean())/max(lum.ravel()[dark].mean(),.05*base)),
        nrmse=norm(x-ref)/norm(ref), reference_noise=norm((a-b)/2)/norm(ref),
        negatives=int((x < -1e-6).sum()), isolated=isolated(x),
        clipped=float(1-x.sum()/off.sum()))
    if prev is not None:
        xp,rp = prev
        values['temporal'] = norm((x-xp)-(ref-rp))/norm(ref)
    return values


def failures(row, control):
    out = [k for k in ('energy','channel','tile','dark','nrmse','reference_noise',
                       'temporal','negatives','isolated') if k in row and abs(row[k])>LIMITS[k]]
    if row['nrmse'] > control['nrmse']+LIMITS['excess']:
        out.append('excess')
    if abs(row['clipped']-control['clipped']) > LIMITS['clip_gap']:
        out.append('clip_gap')
    return out


def throughput(rows, protocol):
    b = protocol['budget']
    expected = {(i,j) for i in range(len(protocol['families'])) for j in range(b['trials'])}
    if len(rows)!=len(expected) or {(r['frame'],r['trial']) for r in rows}!=expected:
        raise ValueError('Incomplete or duplicate evidence')
    if protocol['tier']!='full':
        return dict(eligible=False, speedup=None, reason='smoke')
    def total(engine):
        times = {}
        for row in rows:
            seconds = row[engine]['seconds']
            if len(seconds)!=b['repeats'] or not all(math.isfinite(v) and v>0 for v in seconds):
                raise ValueError('Incomplete or invalid timings')
            times.setdefault(row['frame'],[]).append(median(seconds))
        return sum(median(v) for v in times.values())
    t,base = total('neo'),total('cycles')
    ok = not any(r[k]['failed'] for r in rows for k in ('neo','cycles'))
    return dict(eligible=ok, speedup=base/t if ok else None, neo_s=t, cycles_s=base,
                reason='qualified' if ok else 'quality')
