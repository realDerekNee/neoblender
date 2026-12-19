"""Validate the three masters, using the archived pre-change times as ceilings.

Expected inputs in results: SCENE.json (CLI output), SCENE-parity.csv.
Writes gate.csv and fails on any regression or silent route switch.
"""
import csv
import json
import math
from pathlib import Path
import sys


def check(scene, count, limit, directory):
    data = json.loads((directory / f'{scene}.json').read_text())
    d = data['artifacts'][0]['details']
    with (directory / f'{scene}-parity.csv').open() as file:
        frames = list(csv.DictReader(file))
    if [int(f['frame']) for f in frames] != list(range(count)):
        raise ValueError(f'{scene} needs a complete reference sequence')
    gaps = [float(f['delta_db']) for f in frames]
    if not all(map(math.isfinite, gaps)):
        raise ValueError('Invalid score')
    n = d['width'] * d['height']
    filtered = d['temporal_motion_frames'] + d['temporal_interiors']
    ok = (d['gpu'] and not d['cpu_frames'] and not d['single_frame_gpu_frames']
          and d['frames'] == count and (d['width'], d['height']) == (1920, 1080)
          and d['requested_spp'] == 64
          and d['temporal_keys'] + d['temporal_interiors'] + d['static_reuse_frames'] == count
          and 0 < filtered <= count and 0 < d['temporal_min_history_pixels'] <= n
          and filtered*d['temporal_min_history_pixels'] <= d['temporal_history_pixels'] <= n*filtered)
    if scene == 'fast':
        ok = ok and d['temporal_motion_frames'] == count
    seconds = d['ms']/1000
    return dict(scene=scene, frames=count, path_ok=ok, before_s=limit, video_s=seconds,
                time_ok=0 < seconds <= limit, pass_frames=sum(g >= 0 for g in gaps),
                worst_frame=gaps.index(min(gaps)), min_delta_db=min(gaps),
                mean_history_fraction=d['temporal_history_pixels']/max(1, n*filtered),
                min_history_fraction=d['temporal_min_history_pixels']/n,
                passed=ok and 0 < seconds <= limit and min(gaps) >= 0)


if __name__ == '__main__':
    baseline, out = map(Path, sys.argv[1:])
    with baseline.open() as f:
        times = {r['scene']: float(r['clip_s']) for r in csv.DictReader(f) if r['stage'] == 'before'}
    rows = [check(s, n, times[s], out) for s, n in [('phone', 181), ('fast', 25), ('detail', 25)]]
    with (out/'gate.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row['scene'], 'PASS' if row['passed'] else 'FAIL', row['pass_frames'], '/', row['frames'])
    sys.exit(int(not all(r['passed'] for r in rows)))
