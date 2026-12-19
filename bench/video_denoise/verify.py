"""Require all four sequences, independent regional and temporal parity and real history.

For the three 1080p masters the archived pre-change times are hard ceilings.
P8 is the independent 192 x 128 physics-audit motion test, without a time target.
Every reported frame, region and transition must pass. Incomplete evidence fails.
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
    width, height = (192, 128) if scene == 'p8' else (1920, 1080)
    n = width * height
    fallback = d['cpu_frames'] + d['single_frame_gpu_frames']
    filtered = d['temporal_motion_frames'] + d['temporal_interiors']
    # Guard against a token, one-pixel history counter. This coverage floor
    # is specific to these continuous test shots, not a renderer constraint.
    ok = (d['gpu'] and not fallback and d['frames'] == count
          and (d['width'], d['height']) == (width, height) and d['requested_spp'] == 64
          and d['temporal_keys'] + d['temporal_interiors'] + d['static_reuse_frames'] == count
          and 0 <= d['temporal_motion_frames'] <= d['temporal_keys'] <= count
          and min(d['temporal_interiors'], d['static_reuse_frames']) >= 0
          and 0 < filtered <= count and n*.01 <= d['temporal_min_history_pixels'] <= n
          and filtered*d['temporal_min_history_pixels'] <= d['temporal_history_pixels'] <= n*filtered)
    if scene in ('fast', 'p8'):
        ok = ok and d['temporal_motion_frames'] == count

    def number(row, name):
        try:
            value = float(row.get(name))
        except (ValueError, TypeError):
            return None
        return value if math.isfinite(value) else None

    def delta(row, field, suffix):
        recorded = number(row, field)
        a, b = number(row, 'video'+suffix), number(row, 'still'+suffix)
        if None in (a, b, recorded) or not math.isclose(recorded, a-b, abs_tol=1e-9):
            return None
        return a-b

    def excess(row, suffix):
        a, b = number(row, 'video_'+suffix), number(row, 'still_'+suffix)
        return None if None in (a, b) or min(a,b) < 0 else a-b

    gaps = [delta(f, 'delta_db', '_db') for f in frames]
    crops = [delta(f, 'crop_delta_db', '_crop_db') for f in frames]
    temporal = [excess(f, 'temporal_rmse') for f in frames[1:]]
    pixels = [number(f, 'moving_pixels') for f in frames]
    moving = [excess(f, 'moving_mae') for f, size in zip(frames[1:], pixels[1:]) if size]
    valid_mask = (pixels[0] == 0 and all(p is not None and p.is_integer() and 0 <= p <= n for p in pixels)
                  and len(moving) > 0 and (scene not in ('fast', 'p8') or len(moving) == count-1))
    full_ok = None not in gaps and min(gaps) >= 0
    crop_ok = None not in crops and min(crops) >= 0
    motion_ok = valid_mask and None not in moving and max(moving) <= 0
    temporal_ok = None not in temporal and max(temporal) <= 0
    sweep_ok = True
    if scene == 'phone':
        with (directory / 'sweep-512.csv').open() as file:
            sweep = list(csv.DictReader(file))
        expected = {(str(i), s) for i in range(105, 110) for s in ('still', 'temporal')}
        samples = {(r['frame'], r['stage']): r for r in sweep if r['stage'] != 'previous'}
        pairs = [(number(samples.get((str(i), 'temporal'), {}), key),
                  number(samples.get((str(i), 'still'), {}), key))
                 for i in range(105, 110) for key in ('psnr_db', 'band_db')]
        sweep_ok = (samples.keys() == expected and sum(r['stage'] != 'previous' for r in sweep) == len(expected)
                    and all(a is not None and b is not None and a >= b for a,b in pairs))

    seconds = d['ms']/1000
    time_ok = math.isfinite(seconds) and seconds > 0 and (limit is None or seconds <= limit)
    return dict(scene=scene, frames=count, path_ok=bool(ok), before_s=limit, video_s=seconds,
                time_ok=time_ok, fallback_frames=fallback, fallback_fraction=fallback/count,
                pass_frames=sum(g is not None and g >= 0 for g in gaps), full_ok=full_ok,
                worst_frame=gaps.index(min(gaps)) if None not in gaps else None,
                min_delta_db=min(gaps) if None not in gaps else None,
                crop_pass=sum(g is not None and g >= 0 for g in crops), crop_ok=crop_ok,
                min_crop_db=min(crops) if None not in crops else None, sweep_512_ok=sweep_ok,
                moving_pass=sum(v is not None and v <= 0 for v in moving), moving_pairs=len(moving),
                motion_ok=motion_ok, max_moving_excess=max(moving) if moving and None not in moving else None,
                temporal_pass=sum(v is not None and v <= 0 for v in temporal), temporal_ok=temporal_ok,
                max_temporal_excess=max(temporal) if None not in temporal else None,
                mean_history_fraction=d['temporal_history_pixels']/max(1, n*filtered),
                min_history_fraction=d['temporal_min_history_pixels']/n,
                passed=bool(ok and time_ok and full_ok and crop_ok and motion_ok and temporal_ok and sweep_ok))


if __name__ == '__main__':
    baseline, out = map(Path, sys.argv[1:])
    with baseline.open() as f:
        times = {r['scene']: float(r['clip_s']) for r in csv.DictReader(f) if r['stage'] == 'before'}
    rows = [check(s, n, times[s], out) for s, n in [('phone', 181), ('fast', 25), ('detail', 25)]]
    rows.append(check('p8', 17, None, out))
    with (out/'gate.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)
    sys.exit(int(not all(r['passed'] for r in rows)))
