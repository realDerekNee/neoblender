"""Verify alternating runs and equal inputs before comparing warm frame times."""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

from tables import write


def inputs(run):
    env = {k: str(v) for k, v in run['env'].items() if k != 'NB_COMPARE_R20'}
    return (run['entry'], run['size'], run['spp'], run.get('sample_group'), run['input_sha256'],
            run.get('active'), env, len(run['ms']))


def compare(runs):
    tickets = defaultdict(list)
    for run in runs:
        tickets[run['scene'], run['ticket'], run['seed']].append(run)
    details = []
    totals = defaultdict(lambda: defaultdict(list))
    # A one-process smoke test in each build is not a paired timing series.
    expected = set()
    paired = {key[0] for key, group in tickets.items() if len(group) >= 4
              and any(r['arm'] != 'new' for r in group)}
    builds = {}
    for (scene, ticket, seed), group in tickets.items():
        if scene not in paired:
            continue
        group.sort(key=lambda r: r['slot'])
        arms = [r['arm'] for r in group]
        if (len(group) < 4 or len(group) % 2 or set(arms) not in ({'old', 'new'}, {'protected', 'new'})
                or arms != arms[:2] * (len(group)//2)):
            raise ValueError(f'not alternating {scene} {ticket} {seed} {arms}')
        old = next(a for a in arms if a != 'new')
        expected.add((scene, old))
        hot = defaultdict(list)
        variants = defaultdict(set)
        for slot, run in enumerate(group):
            if run['slot'] != slot or inputs(run) != inputs(group[0]):
                raise ValueError(f'different measurement conditions {scene} {ticket} {seed}')
            if run['arm'] == 'protected' and (str(run['env'].get('NB_COMPARE_R20')) != '1'
                                           or run.get('wave_target_ms') != 40
                                           or run.get('material_queries')):
                raise ValueError('protected arm not eligible for the dense wave control')
            if builds.setdefault((scene, run['arm']), run['exe']) != run['exe']:
                raise ValueError('different programs within one arm')
            if run['arm'] == 'new' and 'NB_COMPARE_R20' in run['env']:
                raise ValueError('control in new arm')
            variants[run['arm']].add(run['exe'])
            if len(run['ms']) < 2 or any(not math.isfinite(t) or t <= 0. for t in run['ms']):
                raise ValueError('missing or invalid timings')
            hot[run['arm']].extend(run['ms'][1:])
            totals[scene, old][run['arm']].extend(run['ms'][1:])
        if any(len(v) != 1 for v in variants.values()):
            raise ValueError('different programs within one arm')
        if (variants[old] == variants['new']) != (old == 'protected'):
            raise ValueError('incorrect program identity')
        details.append(row(scene, ticket, seed, old, hot, '/'.join(arms)))
    for scene, old in sorted(expected):
        details.append(row(scene, 'pooled', 'all', old, totals[scene, old], ''))
    return details


def row(scene, ticket, seed, control, samples, order):
    a = median(samples[control])
    b = median(samples['new'])
    return dict(scene=scene, ticket=ticket, seed=seed, order=order, control=control,
                warm_per_arm=len(samples['new']), control_ms=round(a, 6), new_ms=round(b, 6),
                change_pct=round(100*(b/a - 1), 4), no_slowdown=b <= a)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('--write', action='store_true')
    p.add_argument('--require', nargs='+', default=[])
    args = p.parse_args()
    data = compare(json.loads((args.folder/'runs.json').read_text()))
    if args.write and data:
        write(args.folder/'pairs.csv', data)
    seen = set()
    for r in data:
        if r['ticket'] == 'pooled':
            print(r['scene'], r['control'], r['control_ms'], r['new_ms'], r['change_pct'], '%')
            if r['no_slowdown']:
                seen.add(r['scene'])
    if set(args.require) - seen:
        raise SystemExit(f'missing or slower pairs {sorted(set(args.require)-seen)}')
