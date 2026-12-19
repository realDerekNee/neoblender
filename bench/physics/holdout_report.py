"""Re-score a sealed draw and export the actual per-frame, per-seed failures."""
import argparse
import csv
from pathlib import Path
from statistics import median

from blind import canonical, load, verify
from holdout import score


def failing_values(measurement, control, limits):
    """Keep signs for bias. Excess and clip-gap are differences of ratios."""
    for gate in measurement['failed']:
        if gate == 'excess':
            value = measurement['nrmse'] - control['nrmse']
        elif gate == 'clip_gap':
            value = abs(measurement['clipped'] - control['clipped'])
        else:
            value = measurement[gate]
        unit = 'pixels' if gate == 'isolated' else 'channels' if gate == 'negatives' else 'fraction'
        yield dict(gate=gate, value=value, limit=limits[gate], unit=unit)


def rows(p, pack, results):
    for ref, result in results.items():
        for sample in result['rows']:
            frame, trial = sample['frame'], sample['trial']
            key = dict(ref=ref, revision=result['revision'], frame=f'f{frame:02d}',
                       family=p['families'][frame], trial=trial, seed=pack['seeds'][trial])
            for engine in ('neo', 'cycles'):
                m = sample[engine]
                timed = m['seconds']
                record = dict(key, engine=engine, **{k: v for k, v in m.items()
                                                      if k not in ('seconds', 'failed')})
                record['median_s'] = median(timed) if timed else ''
                record['failed'] = '|'.join(m['failed'])
                failed = [dict(key, engine=engine, **bad) for bad in
                          failing_values(m, sample['cycles'], p['limits'])]
                yield record, failed


def write_tables(dest, p, pack, results):
    dest.mkdir(parents=True, exist_ok=True)
    keys = ['ref', 'revision', 'frame', 'family', 'trial', 'seed', 'engine']
    metrics = ['energy', 'channel', 'tile', 'dark', 'nrmse', 'reference_noise',
               'temporal', 'negatives', 'isolated', 'clipped', 'median_s', 'failed']
    with (dest/'frames.csv').open('w', newline='') as a, (dest/'failures.csv').open('w', newline='') as b:
        frames = csv.DictWriter(a, keys + metrics)
        failures = csv.DictWriter(b, keys + ['gate', 'value', 'limit', 'unit'])
        frames.writeheader()
        failures.writeheader()
        for record, failed in rows(p, pack, results):
            frames.writerow(record)
            failures.writerows(failed)


def export(source, receipt, dest):
    p, pack = verify(source, receipt)
    result = score(source, receipt)
    if canonical(result) != canonical(load(source/'result.json')):
        raise ValueError('Saved result differs from recomputation')
    write_tables(dest, p, pack, result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('digest')
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    runs = export(args.folder.resolve(), args.digest, args.out)
    for name, run in runs.items():
        print(name, run['reason'], run['speedup'])
    raise SystemExit(int(any(run['reason'] == 'quality' for run in runs.values())))
