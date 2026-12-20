"""Attribute full-frame and crop losses to disjoint, independently defined masks.

Masks are derived solely from the frozen still. Boxes use 1080p coordinates.
One CSV row per frame, metric and partition. The sum of signed channel SSE
is checked against the actual unrounded parity gate, including improvements.
"""
import csv
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter

H, W = 1080, 1920


def decoder(movie):
    if 'RGBREADER' in os.environ:
        return [os.environ['RGBREADER'], movie]
    return ['ffmpeg', '-v', 'error', '-threads', '2', '-i', movie,
            '-pix_fmt', 'rgb24', '-f', 'rawvideo', '-']


def image(path):
    with Image.open(path) as im:
        assert im.size == (W, H)
        return np.asarray(im.convert('RGB'), dtype='f')


def masks(still):
    y = (.2126 * still[:, :, 0] + .7152 * still[:, :, 1] + .0722 * still[:, :, 2])
    dy, dx = np.gradient(y)
    slope = uniform_filter(np.hypot(dx, dy), 7)
    feature = np.digitize(slope, [.36, 1.5, 4.5])
    yield 'feature', feature, ('flat', 'gradient', 'shoulder', 'edge')
    row, col = np.ogrid[:1080, :1920]
    # Screen space, not object IDs. The two vertical cuts isolate the hard gate.
    zones = (col >= 740).astype(int) + (col >= 1030) + (col >= 1100) + (col >= 1530)
    zone = 3 * zones + (row >= 365).astype(int) + (row >= 750)
    yield 'zone', zone, tuple(f'{x}_{h}' for x in ['left','white','band','front','right']
                              for h in ['cap','camera','body'])


def evaluate(out, reference):
    with (out / 'phone-parity.csv').open() as f:
        gates = list(csv.DictReader(f))
    assert len(gates) == 181
    with subprocess.Popen(decoder(out / 'phone-rgb.mp4'), stdout=subprocess.PIPE) as p:
        for i, gate in enumerate(gates):
            raw = p.stdout.read(1080*1920*3)
            assert int(gate['frame']) == i
            still = image(reference / f'anchors/{i:03}.png')
            ref = image(reference / f'gt-256-phone/{i:03}.png')
            video = np.frombuffer(raw, 'u1').reshape(1080, 1920, 3).astype('f')
            loss = ((video-ref)**2-(still-ref)**2).sum(2)
            for kind, ids, names in masks(still):
                for metric, area in [('full', np.s_[:,:]), ('crop', np.s_[310:1040,1030:1100])]:
                    suffix = '_db' if metric == 'full' else '_crop_db'
                    def mse(prefix):
                        return 255**2 * 10**(-float(gate[prefix + suffix])/10)
                    values = np.bincount(ids[area].ravel(), loss[area].ravel(), minlength=len(names))
                    gap = mse('video') - mse('still')
                    assert abs(values.sum()/(3*loss[area].size)-gap) < 1.e-7
                    yield dict(frame=i, gate=metric, kind=kind, failed=int(gap > 0),
                               leader=names[values.argmax()] if gap > 0 else '',
                               excess_sse=int(values.sum()), **dict(zip(names, map(int, values))))
        assert not p.stdout.read() and p.wait() == 0


def write(rows, dest):
    for kind in ('zone','feature'):
        parts = [r for r in rows if r['kind'] == kind]
        with (dest / f'{kind}-loss.csv').open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=parts[0])
            w.writeheader()
            w.writerows(parts)
        for gate in ('full','crop'):
            bad = [r for r in parts if r['gate']==gate and r['failed']]
            print(kind, gate, len(bad), Counter(r['leader'] for r in bad))
            print({k: round(sum(r[k] for r in bad)/1e6,3) for k in list(parts[0])[5:]})


if __name__ == '__main__':
    source, data, report = map(Path, sys.argv[1:])
    write(list(evaluate(source, data)), report)
