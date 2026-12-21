"""Check full spatial coverage of a formerly interrupted band, without rendering."""
import argparse
import csv
import gzip
import json
from pathlib import Path

from tables import key


def intervals(folder, scene, seed, frame, group, first, rows):
    if min(frame, group, first) < 0 or rows <= 0:
        raise ValueError('invalid interval')
    runs = json.loads((folder/'runs.json').read_text())
    pending = {key(r): [] for r in runs if r['scene'] == scene and r['seed'] == seed and r['arm'] == 'new'}
    if not pending:
        raise ValueError('no matching run')
    with gzip.open(folder/'commands.csv.gz', 'rt') as f:
        for r in csv.DictReader(f):
            if (key(r) in pending and r['phase'] == 'camera' and int(r['frame']) == frame
                    and int(r['group']) == group and int(r['first']) < first + rows
                    and int(r['first']) + int(r['rows']) > first):
                pending[key(r)].append(r)
    result = []
    for identity, hits in pending.items():
        covered = first
        for r in hits:
            start, count = int(r['first']), int(r['rows'])
            if not int(r['segment']):
                if max(start, first) != covered:
                    raise ValueError(f'gap or overlap in {identity}')
                covered = min(first + rows, start + count)
            result.append(dict(r, ms=int(r['gpu_ns'])/1_000_000))
        if covered != first + rows:
            raise ValueError(f'missing interval in {identity}')
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('scene')
    for name in ('seed', 'frame', 'group', 'first', 'rows'):
        p.add_argument(name, type=int)
    args = p.parse_args()
    for row in intervals(**vars(args)):
        print('ticket', row['ticket'], 'slot', row['slot'], 'seq', row['seq'],
              'rows', row['first'], '+', row['rows'], 'segment', row['segment'], row['ms'], 'ms')
