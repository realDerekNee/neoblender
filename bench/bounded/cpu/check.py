"""Offline coverage and termination checks for the R21 CPU evidence."""
import csv
import gzip
import hashlib
import json
from collections import Counter
from itertools import accumulate
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / 'evidence'


def main():
    info = json.loads((ROOT/'scan-cpu.json').read_text())
    bins = [Counter(), Counter()]
    peaks, totals = {}, Counter()
    digest = hashlib.sha256()
    # The first run predates the six supplemental columns. Reconstruct
    # its byte stream from the common columns and the recorded deltas.
    baseline = hashlib.sha256()
    distances = {tuple(r[:3]): r[3:] for r in info['min_dist_delta']}
    count = 0
    keys = ['stages', 'steps', 'last_step', 'depth', 'transparent', 'shadow', 'queries',
            'rays', 'nodes', 'max_nodes', 'max_instances', 'stack', 'repeats', 'self', 'main', 'ao']
    with gzip.open(ROOT/'scan-cpu.csv.gz', 'rb') as stream:
        if hashlib.sha256(stream.read()).hexdigest() != info['guarded_sha256']:
            raise ValueError('changed replay file')
    with gzip.open(ROOT/'scan-cpu.csv.gz', 'rt') as stream:
        reader = csv.DictReader(stream)
        names = reader.fieldnames[:reader.fieldnames.index('bin1')]
        baseline.update((','.join(names)+'\n').encode())
        for i, row in enumerate(reader):
            pos = [int(row[k]) for k in ('x', 'y', 'sample')]
            if pos != [i % 2538, 214 + i // 5076, 6 + (i // 2538) % 2]:
                raise ValueError(f'wrong lane {pos} at {i}')
            if int(row['bad']) or int(row['capped']) or int(row['last_step']) >= 96:
                raise ValueError(f'invalid path {pos}')
            if int(row['stack']) > 64 or int(row['shadow']) > 256 or int(row['max_candidates']) > 4096:
                raise ValueError(f'guard failure at {pos}')
            stages = int(row['stages'])
            if not 1 <= stages <= 3:
                raise ValueError('bad stage count')
            for j, field in enumerate(('bin1', 'bin2')):
                b = int(row[field])
                if (j+1 < stages and not 0 <= b < 64) or (j+1 >= stages and b != 64):
                    raise ValueError(f'bad bin at {pos}')
                if b != 64:
                    bins[j][b] += 1
            for k in keys:
                value = int(row[k])
                totals[k] += value
                if k not in peaks or peaks[k][0] < value:
                    peaks[k] = value, pos
            if tuple(pos) in distances:
                old, new = distances.pop(tuple(pos))
                if row['min_dist'] != new:
                    raise ValueError(f'inconsistent distance at {pos}')
                row['min_dist'] = old
            baseline.update((','.join(row[k] for k in names)+'\n').encode())
            common = [row[k] for k in info['counters']]
            digest.update((','.join(common)+'\n').encode())
            count += 1
    if distances or baseline.hexdigest() != info['unguarded_sha256']:
        raise ValueError('pre-guard replay mismatch')
    if count != 2538 * 28 * 2 or digest.hexdigest() != info['common_sha256']:
        raise ValueError('coverage or pre/post counters mismatch')
    for j, hist in enumerate(bins):
        offsets = list(accumulate((hist[b] for b in range(64)), initial=0))
        if offsets[-1] > count or offsets[-1] != totals['stages'] - count - sum(bins[1-j].values()):
            raise ValueError('queue overflow')
        print(f'stage {j+1} continuations {offsets[-1]}')
    print('paths', count, 'intersections', totals['rays'], 'AO', totals['ao'],
          'explicit queries', totals['queries'], 'near-zero', totals['self'])
    for k in keys:
        print(k, *peaks[k])


if __name__ == '__main__':
    main()
