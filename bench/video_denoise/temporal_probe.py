"""Localize temporal parity failures and test one display-space smoothing hypothesis.

This is an offline diagnostic. It never writes the timed movie, the production
scores, or timing metadata. Only the movie is available to the optional filter.
The control stills and independent references are used for measurement only.
"""
import argparse
import csv
from pathlib import Path
import subprocess

import numpy as np

from parity import H, W, REGIONS, SPECS, metrics, read
from region_loss import masks


def residual_regions(index, residuals, previous, still):
    """Allocate the exact excess sum of squares to each independent partition."""
    a, b, g = residuals
    last_a, last_b, last_g = previous
    excess = ((a - last_a)**2 - (b - last_b)**2).sum(axis=2)
    motion = np.max(abs(g - last_g), axis=-1) > 16
    row = dict(frame=index, excess_sse=int(excess.sum(dtype='d')),
               motion=int(excess[motion].sum(dtype='d')), other=int(excess[~motion].sum(dtype='d')))
    if row['motion'] + row['other'] != row['excess_sse']:
        raise ValueError('incomplete motion partition')
    for group, ids, names in masks(still):
        sums = np.bincount(ids.ravel(), weights=excess.ravel(), minlength=len(names))
        if sums.sum() != row['excess_sse']:
            raise ValueError('incomplete ' + group + ' partition')
        row[group] = names[np.argmax(sums)]
        row.update(zip(names, map(int, sums)))
    return row


def triplet(before, now, after):
    """Test whether the error behaves like a one-frame change in radiance.

    This symmetric estimate can also attenuate real short-lived features.
    It is deliberately separate from the renderer and the acceptance gate.
    """
    if (before is None or after is None or np.array_equal(now, before) or np.array_equal(now, after)):
        return now
    jump = before - after
    curve = before + after - 2 * now
    variance = (np.einsum('...i,...i->...', jump, jump)
                + .5 * np.einsum('...i,...i->...', curve, curve)) / (3 * 19**2)
    gain = .26 / (1 + variance**2)
    return np.floor(now + gain[..., None] * curve + .5)


def frames(path, count):
    with subprocess.Popen(['ffmpeg', '-nostdin', '-xerror', '-v', 'error', '-threads', '2',
                           '-i', path, '-fps_mode', 'passthrough', '-pix_fmt', 'rgb24',
                           '-f', 'rawvideo', '-'], stdout=subprocess.PIPE) as decoder:
        for i in range(count):
            data = decoder.stdout.read(H * W * 3)
            if len(data) != H * W * 3:
                raise ValueError(f'frame {i} missing or incomplete')
            yield np.frombuffer(data, np.uint8).reshape(H, W, 3).astype('f')
        if decoder.stdout.read(1) or decoder.wait():
            raise ValueError('unexpected movie length or decode error')


def write(path, rows):
    with path.open('w', newline='') as file:
        if rows:
            writer = csv.DictWriter(file, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


def measure(directory, data):
    _, count, *_ = SPECS['phone']
    rect = REGIONS['phone'][1:]
    with (directory / 'phone-parity.csv').open() as file:
        gates = list(csv.DictReader(file))
    if len(gates) != count:
        raise ValueError('expected complete official scores')
    seq = frames(directory / 'phone-rgb.mp4', count)
    now = next(seq)
    before = old = old_probe = None
    failed, probe = [], []
    for i, expected in enumerate(gates):
        after = next(seq, None)
        filtered = triplet(before, now, after)
        still = read(data / 'anchors' / f'{i:03}.png')
        ref = read(data / 'gt-256-phone' / f'{i:03}.png')
        row, current = metrics(i, now, still, ref, rect, old)
        for key, value in row.items():
            if value is not None and abs(float(expected[key]) - value) > 1.e-8:
                raise ValueError(f'official score mismatch at {i} for {key}')
        if i and row['video_temporal_rmse'] > row['still_temporal_rmse']:
            part = residual_regions(i, current, old, still)
            excess = (row['video_temporal_rmse']**2 - row['still_temporal_rmse']**2) * H * W * 3
            if abs(part['excess_sse'] - excess) > 1.e-4:
                raise ValueError(f'residual mismatch at {i}')
            failed.append(part)
        comparison, old_probe = metrics(i, filtered, still, ref, rect, old_probe)
        comparison['changed_values'] = int(np.count_nonzero(filtered != now))
        comparison['max_change'] = int(np.max(abs(filtered - now)))
        probe.append(comparison)
        before, now, old = now, after, current
    dest = directory / 'diagnostics'
    dest.mkdir(exist_ok=True)
    write(dest / 'time-failures.csv', failed)
    write(dest / 'display-probe.csv', probe)
    print(len(failed), 'temporal failures in the timed movie')
    print(sum(r['video_temporal_rmse'] > r['still_temporal_rmse'] for r in probe[1:]),
          'after the offline probe')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('data', type=Path)
    args = parser.parse_args()
    measure(args.directory, args.data)
