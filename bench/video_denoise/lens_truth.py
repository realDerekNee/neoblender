"""Check a thin reflection against independent, linear, unfiltered path samples.

The input NPZ holds the same native 20 x 72 window for each observation.
Coordinate order is frame F142..146, lens (upper/right/lower), y, x, RGB.
A and B have 65536 spp each. Off has 4096 spp with the strip emitter
disabled. The row is the sampling unit, not a 2-D smoothed thumbnail.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from glints import COLUMNS

HEIGHTS = (237, 324, 409)
WEIGHTS = np.array([.2126, .7152, .0722])


def profiles(light):
    """Analyze rows y-30..y+30. Center is x, flanks x-3 and x+3."""
    ribbon = light[6:67]
    center = ribbon[:, 9:12].mean(axis=1)
    contrast = center - ribbon[:, [7, 13]].mean(axis=1)
    weight = ribbon[:, 8:13]
    weight = weight - weight.min(axis=1, keepdims=True)
    mass = weight.sum(axis=1)
    centroid = np.divide(weight @ np.arange(-2, 3), mass,
                         where=mass > 0, out=np.full_like(mass, np.nan))
    return center, contrast, centroid


def measure(cubes):
    samples = []
    stats = []
    for key in ('a', 'b', 'off'):
        x = cubes[key]
        if x.shape != (5, 3, 72, 20, 3) or not np.isfinite(x).all() or (x < 0).any():
            raise ValueError(f'invalid linear data for {key}')
    for i, frame in enumerate(range(142, 147)):
        for j, (x, y) in enumerate(zip(COLUMNS[frame - 136], HEIGHTS)):
            a, b, off = (cubes[k][i, j] @ WEIGHTS for k in ('a', 'b', 'off'))
            if np.array_equal(a, b):
                raise ValueError('duplicate seed output')
            ca, da, xa = profiles(a - off)
            cb, db, xb = profiles(b - off)
            center, contrast, delta = profiles((a + b) * .5 - off)
            for row in range(61):
                samples.append(dict(frame=frame, lens=j + 1, x=x, y=y + row - 30,
                                    center_a=ca[row], center_b=cb[row],
                                    contrast_a=da[row], contrast_b=db[row],
                                    center=center[row], contrast=contrast[row],
                                    centroid_px=delta[row]))
            mid = slice(18, 43)
            stats.append(dict(
                frame=frame, lens=j + 1, x=x, y=y,
                both_lit=int(((ca > 0) & (cb > 0)).sum()),
                above_flanks=int((contrast > 0).sum()),
                above_flanks_both=int(((da > 0) & (db > 0)).sum()),
                central_above=int((contrast[mid] > 0).sum()),
                min_contrast=contrast.min(), mean_contrast=contrast.mean(),
                center_delta_pct=100 * abs(ca.mean() - cb.mean()) / max(1e-12, center.mean()),
                center_a=ca.mean(), center_b=cb.mean(),
                centroid_std_px=delta.std(), central_std_px=delta[mid].std(),
                central_offset_px=delta[mid].mean(),
                centroid_split_rms_px=np.mean((xa[mid] - xb[mid]) ** 2) ** .5))
    return samples, stats


def save(directory):
    with np.load(directory / 'native-strips.npz', allow_pickle=False) as archive:
        rows = measure(dict(archive))
    for name, values in zip(('rows', 'summary'), rows):
        with (directory / f'{name}.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    save(parser.parse_args().directory)
