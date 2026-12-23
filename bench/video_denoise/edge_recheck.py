"""Recheck previously failing phone transitions on the new timed RGB movie.

Only the transitions that failed the time gate in either run are decomposed.
For each transition, sum the video error minus the still error within the
same independent gradient masks. Positive excess means the video lost.
"""
import csv
from pathlib import Path
import sys

import numpy as np

from parity import H, W, REGIONS, SPECS, metrics, read
from temporal_probe import frames, residual_regions, write


def failures(directory, count):
    with (directory / 'phone-parity.csv').open() as f:
        rows = list(csv.DictReader(f))
    if [int(r['frame']) for r in rows] != list(range(count)):
        raise ValueError('expected complete phone sequence')
    return {i for i, r in enumerate(rows) if i and
            float(r['video_temporal_rmse']) > float(r['still_temporal_rmse'])}, rows


def review(previous, current, data):
    _, count, *_ = SPECS['phone']
    old, _ = failures(previous, count)
    new, scores = failures(current, count)
    transitions = old | new
    required = transitions | {i - 1 for i in transitions} | set(range(count - 3, count))
    rows, tail = [], []
    past = None
    for i, image in enumerate(frames(current / 'phone-rgb.mp4', count)):
        if i not in required:
            past = None
            continue
        still = read(data / 'anchors' / f'{i:03}.png')
        ref = read(data / 'gt-256-phone' / f'{i:03}.png')
        row, errors = metrics(i, image, still, ref, REGIONS['phone'][1:], past)
        if i in transitions:
            part = residual_regions(i, errors, past, still)
            for k in ('video_temporal_rmse', 'still_temporal_rmse'):
                if abs(row[k] - float(scores[i][k])) > 1.e-8:
                    raise ValueError(f'official score mismatch F{i}')
            excess = (row['video_temporal_rmse']**2 - row['still_temporal_rmse']**2) * H * W * 3
            if abs(part['excess_sse'] - excess) > 1.e-4:
                raise ValueError(f'residual mismatch F{i}')
            rows.append(dict(previous_failure=i in old, current_failure=i in new, **part))
        if i >= count - 3:
            tail.append((image, still, ref))
        past = errors
    write(current / 'edge-recheck.csv', rows)
    held = []
    for source, (a, b, c) in zip(('movie', 'still', 'reference'), zip(*tail)):
        held.append(dict(source=source, n178_179=np.count_nonzero(a != b), n179_180=np.count_nonzero(b != c),
                         max178_179=int(np.max(abs(a - b))), max179_180=int(np.max(abs(b - c)))))
    write(current / 'hold-check.csv', held)
    print('resolved', sorted(old - new), 'new', sorted(new - old), 'remaining', sorted(old & new))
    if any(row['n179_180'] for row in held):
        raise ValueError('final hold changed')


if __name__ == '__main__':
    review(*map(Path, sys.argv[1:]))
