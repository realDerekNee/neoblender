"""Reconcile NB_VIDEO_SAMPLE_LOG stderr with the movie's path counters.

Usage: python path_audit.py scene renderer.err movie.json output_directory
The spatial CSV contains only nonempty suffix queues. Prefixes are uniform
across the frame. The lower-resolution guide is accounted for separately.
"""
import argparse
import csv
import json
import math
import re
from pathlib import Path


LINE = re.compile(r'NB_VIDEO_PLAN frame=(\d+) width=(\d+) height=(\d+) tile=(\d+) '
                  r'prefix=(\d+) guide=(\d+) limits=(\[.*?\]) counts=(\[.*?\]) tiles=(\[.*\])')


VISIBILITY = re.compile(r'NB_VIDEO_VISIBILITY frame=(\d+) first=(\[.*?\]) confirmed=(\[.*?\])')


def parse(lines):
    plans = {}
    confirmations = {}
    for line in lines:
        if line.startswith('NB_VIDEO_VISIBILITY '):
            match = VISIBILITY.fullmatch(line.rstrip())
            if not match:
                raise ValueError('malformed visibility check')
            i = int(match[1])
            if i in confirmations or i in plans:
                raise ValueError(f'duplicate or late visibility check F{i}')
            confirmations[i] = (json.loads(match[2]), json.loads(match[3]))
            continue
        if not line.startswith('NB_VIDEO_PLAN '):
            continue
        match = LINE.fullmatch(line.rstrip())
        if not match:
            raise ValueError('malformed sample plan')
        i, w, h, side, prefix, guide = map(int, match.groups()[:6])
        limits, counts, tiles = map(json.loads, match.groups()[6:])
        if i in plans or min(w, h, side) < 1:
            raise ValueError(f'invalid or duplicate plan F{i}')
        cols = (w + side - 1) // side
        if len(tiles) != cols * ((h + side - 1) // side):
            raise ValueError(f'tile count F{i}')
        for row in (limits, counts, *tiles):
            if len(row) != 4 or not all(type(v) is int and v >= 0 for v in row):
                raise ValueError(f'invalid queue F{i}')
        if min(limits) < prefix or list(map(sum, zip(*tiles))) != counts:
            raise ValueError(f'queue totals F{i}')
        costs = [n - prefix for n in limits]
        grid = []
        for index, values in enumerate(tiles):
            x, y = index % cols * side, index // cols * side
            area = min(side, w - x) * min(side, h - y)
            if sum(values) > area:
                raise ValueError(f'overbooked tile F{i} at {x},{y}')
            if sum(values):
                grid.append([i, x, y, area, *values, *(v * c for v, c in zip(values, costs))])
        plans[i] = (w, h, prefix, guide, limits, counts, grid)
    for i, (first, confirmed) in confirmations.items():
        if i not in plans:
            raise ValueError(f'missing confirmed plan F{i}')
        w, h, prefix, guide, _, counts, _ = plans[i]
        if (prefix or guide or first != [w*h, 0, 0, 0] or confirmed != counts
                or any(type(v) is not int for v in first + confirmed)):
            raise ValueError(f'visibility counts disagree with repair F{i}')
    return plans


def reconcile(plans, meta):
    frames = []
    cells = []
    n, w, h = (meta[k] for k in ('frames', 'width', 'height'))
    total = dict(keys=0, interiors=0, focus_pixels=0, repaired_pixels=0,
                 observation_paths=0, repair_paths=0, guide_paths=0)
    if not plans or min(plans) < 0 or max(plans) >= n or n-len(plans) != meta['static_reuse_frames']:
        raise ValueError('frame coverage')
    for i in range(n):
        if i not in plans:
            frames.append([i, 'hold', *([0] * 16)])
            continue
        fw, fh, prefix, guide, limits, counts, grid = plans[i]
        if (fw, fh) != (w, h):
            raise ValueError(f'dimension mismatch F{i}')
        # A fixed camera may refresh only accepted queues. Its paired
        # illumination guide still makes this a full observation, even
        # with no unconditional paths. Repairs never render a guide.
        observation = bool(prefix or guide)
        kind = 'key' if observation else 'repair'
        cells.extend(grid)
        suffixes = [count * (end - prefix) for count, end in zip(counts, limits)]
        base = prefix * w * h
        paths = base + sum(suffixes)
        total['keys' if observation else 'interiors'] += 1
        total['focus_pixels' if observation else 'repaired_pixels'] += sum(counts)
        total['observation_paths' if observation else 'repair_paths'] += paths
        total['guide_paths'] += guide
        frames.append([i, kind, base, guide, *limits, *counts, *suffixes, paths+guide, (paths+guide)/(w*h)])
    # For a static scene every non-repaired interior pixel comes from
    # reprojection. Motion observations filter history independently.
    if total['interiors'] and not meta.get('temporal_motion_frames'):
        history = [w*h - sum(row[8:12]) for row in frames if row[1] == 'repair']
        for key, value in [('temporal_history_pixels', sum(history)),
                           ('temporal_min_history_pixels', min(history))]:
            if key in meta and meta[key] != value:
                raise ValueError(f'movie counters disagree with {key} ({value})')
    for key, value in total.items():
        # Older motion-only harnesses omit this counter when there is no repair pass.
        if key == 'repaired_pixels' and not total['interiors'] and 'temporal_repaired_pixels' not in meta:
            continue
        if meta['temporal_' + key] != value:
            raise ValueError(f'movie counters disagree with {key} ({value})')
    return frames, cells


def observation_times(lines, frames, meta):
    """Only the full-resolution substep is between the two GPU timestamps."""
    measurements = {}
    for line in lines:
        if not line.startswith('NB_VIDEO_OBSERVATION '):
            continue
        match = re.fullmatch(r'NB_VIDEO_OBSERVATION frame=(\d+) wavefront_plan=(true|false) gpu_ms=(\S+)',
                             line.rstrip())
        if not match:
            raise ValueError('malformed observation time')
        index, plan, ms = int(match[1]), match[2] == 'true', float(match[3])
        if index in measurements or not math.isfinite(ms) or ms < 0:
            raise ValueError('invalid or duplicate observation time')
        measurements[index] = (plan, ms)
    if not measurements:
        return []  # Archived path logs predate the per-observation clock.
    keys = {f[0]: f[-2] - f[3] for f in frames if f[1] == 'key'}
    if keys.keys() != measurements.keys():
        raise ValueError('observation time coverage')
    pixels = meta['width'] * meta['height']
    return [(i, plan, keys[i], keys[i]/pixels, ms, ms*pixels/keys[i] if keys[i] else None)
            for i, (plan, ms) in sorted(measurements.items())]


def write(scene, log, movie, output):
    details = json.loads(movie.read_text())['artifacts'][0]['details']
    with log.open() as f:
        frames, cells = reconcile(parse(f), details)
    output.mkdir(exist_ok=True, parents=True)
    with log.open() as f:
        timings = observation_times(f, frames, details)
    if timings:
        with (output / f'{scene}-observations.csv').open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['frame', 'wavefront_plan', 'paths', 'spp', 'gpu_ms', 'gpu_ms_per_full_spp'])
            writer.writerows(timings)
    limits, counts, paths = [[f'{name}{i}' for i in range(4)] for name in ('limit', 'count', 'extra')]
    with (output / f'{scene}-paths.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['frame', 'kind', 'prefix_paths', 'guide_paths', *limits, *counts, *paths, 'total', 'spp'])
        writer.writerows(frames)
    with (output / f'{scene}-tiles.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['frame', 'x', 'y', 'pixels', *counts, *paths])
        writer.writerows(cells)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('scene')
    for key in ('log', 'movie', 'output'):
        cli.add_argument(key, type=Path)
    write(**vars(cli.parse_args()))
