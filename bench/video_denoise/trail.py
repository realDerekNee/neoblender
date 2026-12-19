"""Measure red left behind by the ball, including the frame after each rail.

Usage: python3 trail.py fast-before.mp4 fast-rgb.mp4 fast-still gt-256-fast output
The red mask is defined on the independent stills only. A two-pixel margin
excludes antialiased silhouettes. Project the RGB residual against the
vacated colour step. A value of one corresponds to a whole frame of lag.
The lower-frame diagnostic includes changing floor reflections outside the
red mask. Use the same signed projection on all RGB jumps above 40 in
rows 710 onward. It also includes the base of the ball and the rails.
The 256 spp images are independent of the masks and of all three estimates.
"""
import csv
from contextlib import ExitStack
from pathlib import Path
import subprocess as sp
import sys

import numpy as np
from PIL import Image, ImageFilter

from parity import read, score, W, H


def inside(mask):
    return np.asarray(Image.fromarray(mask.astype(np.uint8)).filter(ImageFilter.MinFilter(5))) > 0


def red(image):
    r, g, b = image.transpose(2, 0, 1)
    return (r > 75) & (r - np.maximum(g, b) > 36)


def audit(before, video, still_dir, raw_dir, out):
    rows = []
    prev = None
    with ExitStack() as stack:
        readers = [stack.enter_context(sp.Popen([
            'ffmpeg', '-v', 'error', '-threads', '2', '-i', path, '-pix_fmt', 'rgb24',
            '-f', 'rawvideo', '-'], stdout=sp.PIPE)) for path in (before, video)]
        for index in range(25):
            frames = [np.frombuffer(p.stdout.read(W*H*3), np.uint8).reshape(H,W,3) for p in readers]
            still = read(still_dir / f'{index:03}.png')
            if prev is not None:
                ref = read(raw_dir / f'{index:03}.png')
                lower = np.max(np.abs(prev - still), axis=2) > 40
                lower[:710] = False
                for mode, mask in [('reveal', inside(red(prev) & ~red(still))),
                                   ('cover', inside(red(still) & ~red(prev))),
                                   ('lower', lower)]:
                    if not mask.any():
                        continue
                    delta = prev[mask] - still[mask]
                    energy = np.sum(delta * delta, dtype=np.float64)
                    for name, source in zip(('before', 'temporal', 'still'), [*frames, still]):
                        residual = source[mask] - ref[mask]
                        rows.append(dict(frame=index, region=mode, stage=name, pixels=int(mask.sum()),
                                         step_energy=energy, psnr_db=score(residual),
                                         lag=np.sum(residual*delta, dtype=np.float64)/energy))
            prev = still
        for p in readers:
            assert not p.stdout.read() and p.wait() == 0
    if not rows:
        raise ValueError('Empty motion mask')
    with (out / 'fast-trail.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for region in ('reveal', 'cover', 'lower'):
        if region == 'lower' and not any(r['region'] == region for r in rows):
            continue
        for stage in ('before', 'temporal', 'still'):
            subset = [r for r in rows if r['stage'] == stage and r['region'] == region]
            lag = np.average([r['lag'] for r in subset], weights=[r['step_energy'] for r in subset])
            mse = np.average([10**(-r['psnr_db']/10) for r in subset], weights=[r['pixels'] for r in subset])
            print(region, stage, sum(r['pixels'] for r in subset), f'lag {100*lag:+.3f}% PSNR {-10*np.log10(mse):.3f}')


if __name__ == '__main__':
    audit(*map(Path, sys.argv[1:]))
