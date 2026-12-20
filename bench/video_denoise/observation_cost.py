"""Produce full-resolution sample and GPU cost accounting from path_audit CSVs.

Usage: python observation_cost.py DIRECTORY [SCENE ...]
The inclusive GPU profile includes visibility, temporal reconstruction and
the optional lighting guide. These do not belong to the full-res queues.
"""
import argparse
import csv
import json
import math
from pathlib import Path


def read(path):
    with path.open(newline='') as src:
        return list(csv.DictReader(src))


def by_frame(rows):
    indexed = {int(row['frame']): row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError('duplicate frame')
    return indexed


def account(scene, meta, plans, stages, observations):
    pixels = meta['width'] * meta['height']
    frames = meta['frames']
    plans, stages, keys = map(by_frame, [plans, stages, observations])
    if set(plans) != set(range(frames)) or any(p['kind'] not in ('key', 'repair', 'hold') for p in plans.values()):
        raise ValueError('incomplete plans')
    if set(keys) != {i for i, p in plans.items() if p['kind'] == 'key'}:
        raise ValueError('incomplete observation clocks')
    live = {i for i, p in plans.items() if p['kind'] != 'hold' and int(p['total']) > int(p['guide_paths'])}
    if set(stages) != live or any(r['kind'] != plans[i]['kind'] for i, r in stages.items()):
        raise ValueError('this breakdown requires a compact trace for every active frame')
    if any(k['wavefront_plan'] != 'True' or
           abs(float(k['gpu_ms']) - float(stages[i]['gpu_ms'])) > 1e-4 for i, k in keys.items()):
        raise ValueError('observation clock mismatch')
    result = []
    totals = {}
    for kind, field in [('key', 'temporal_observation_paths'), ('repair', 'temporal_repair_paths')]:
        indices = [i for i in live if plans[i]['kind'] == kind]
        count = 0
        elapsed = 0.
        for name, source in [('prefix', 'prefix_paths')] + [(f'tier{i}', f'extra{i}') for i in range(4)] + [('tail', None)]:
            paths = sum(int(plans[i][source]) for i in indices) if source else 0
            ms = sum(float(stages[i][name + '_ms']) for i in indices)
            buffers = sum(int(stages[i][name + '_buffers']) for i in indices) if source else None
            if min(ms, paths) < 0 or not math.isfinite(ms):
                raise ValueError('invalid stage measurement')
            elapsed += ms
            count += paths
            result.append(dict(scene=scene, kind=kind, group=name, frames=len(indices), paths=paths,
                               spp=paths / (pixels * frames), buffers=buffers, gpu_ms=ms,
                               gpu_ms_per_full_spp=ms*pixels/paths if paths else None))
        totals[kind] = elapsed
        if count != meta[field] or abs(sum(float(stages[i]['gpu_ms']) for i in indices) - elapsed) > 1e-4:
            raise ValueError(f'{kind} total mismatch')
    guide = sum(int(p['guide_paths']) for p in plans.values())
    if guide != meta['temporal_guide_paths']:
        raise ValueError('inconsistent guide count')
    timing = meta.get('timing', {})
    # Resolve::run, filter and motion also call profile_trace. Keep this
    # overhead separate even for scenes without a low-res guide.
    remaining = None
    if 'trace_gpu_ms' in timing:
        remaining = timing['trace_gpu_ms'] - sum(totals.values())
        if not math.isfinite(remaining) or remaining < -.001:
            raise ValueError('unexpected GPU trace residual')
        remaining = max(0., remaining)
    obs = meta['temporal_observation_paths']
    call = timing.get('trace_call_ms')
    summary = dict(scene=scene, frames=frames, observations=len(keys), observation_spp=obs/(pixels*frames),
                   guide_spp=guide/(pixels*frames), repair_spp=meta['temporal_repair_paths']/(pixels*frames),
                   obs_gpu_ms=totals['key'], repair_gpu_ms=totals['repair'], other_gpu_ms=remaining,
                   obs_gpu_ms_per_full_spp=totals['key']*pixels/obs,
                   call_ms=call, call_ms_per_full_spp=call*pixels/(obs+guide) if call is not None else None,
                   reproject_ms=timing.get('reproject_host_ms'), filter_ms=timing.get('filter_host_ms'),
                   movie_ms=meta['ms'])
    return result, summary


def write(root, scenes):
    parts, shots = [], []
    for name in scenes:
        meta = json.loads((root / (name + '.json')).read_text())['artifacts'][0]['details']
        groups, shot = account(name, meta, *(read(root / f'{name}-{t}.csv') for t in ('paths', 'stages', 'observations')))
        parts.extend(groups)
        shots.append(shot)
    for file, rows in [('stage-cost.csv', parts), ('observation-cost.csv', shots)]:
        with (root / file).open('w', newline='') as dst:
            writer = csv.DictWriter(dst, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('directory', type=Path)
    cli.add_argument('scenes', nargs='*', default=['phone', 'fast', 'detail', 'p8'])
    params = cli.parse_args()
    write(params.directory, params.scenes)
