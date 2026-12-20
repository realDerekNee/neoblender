"""Validate two isolated triples before reporting a movie's change in runtime.

python3 timing_pair.py phone OLD NEW LEASE_LOG
Each directory has trials/SCENE-times.csv, trials/RECORD/{SCENE.json,
SCENE-rgb.mp4} and a copy of the selected movie. This comparison measures
elapsed time, not quality parity. Use verify.py for the latter.
"""
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import sys

from movie_times import isolated_median, stream, traced_spp


def digest(path):
    sha = hashlib.sha256()
    with path.open('rb') as src:
        for chunk in iter(lambda: src.read(1024 * 1024), b''):
            sha.update(chunk)
    return sha.hexdigest()


def validate(root, scene, log):
    with (root / 'trials' / (scene + '-times.csv')).open() as src:
        rows = list(csv.DictReader(src))
    seconds = isolated_median(rows, log)
    builds = {r['binary_sha256'] for r in rows}
    if len(builds) != 1 or not re.fullmatch('[0-9a-f]{64}', next(iter(builds))):
        raise ValueError('one recorded binary required per triple')
    count, fps = {'phone': (181, 30), 'fast': (25, 24), 'detail': (25, 24)}[scene]
    options = set()
    for r in rows:
        if r['scene'] != scene or not re.fullmatch(r'[a-zA-Z0-9_-]+', r['record']):
            raise ValueError('wrong scene or record')
        folder = root / 'trials' / r['record']
        source = folder / (scene + '.json')
        movie = folder / (scene + '-rgb.mp4')
        artifact = json.loads(source.read_text())['artifacts'][0]
        d = artifact['details']
        if (not d['gpu'] or d['cpu_frames'] or d['single_frame_gpu_frames'] or
                (d['width'], d['height'], d['frames']) != (1920, 1080, count) or
                d['temporal_interiors'] + d['temporal_motion_frames'] == 0):
            raise ValueError('unexpected video path')
        if (not math.isclose(float(r['seconds']), d['ms']/1000, abs_tol=1e-8) or
                not math.isclose(float(r['spp']), traced_spp(d), abs_tol=1e-8) or
                artifact['bytes'] != movie.stat().st_size or r['sha256'] != digest(movie)):
            raise ValueError('trial mismatch')
        stream(movie, count, fps)
        options.add((d['requested_spp'], d['denoiser']))
        if r['chosen_median'] == 'True':
            if (digest(root / movie.name) != r['sha256'] or
                    digest(root / source.name) != digest(source)):
                raise ValueError('published movie or metadata differs from the median')
            chosen_spp = traced_spp(d)
    if len(options) != 1:
        raise ValueError('mixed render settings')
    return seconds, chosen_spp, options.pop(), {r['record'] for r in rows}


def pair(scene, old, new, log):
    a, first_spp, first, before = validate(old, scene, log)
    b, last_spp, last, after = validate(new, scene, log)
    if first != last or before & after:
        raise ValueError('incompatible settings or shared measurements')
    return dict(scene=scene, before_s=a, after_s=b, before_spp=first_spp, after_spp=last_spp,
                runtime_change_pct=(b/a-1)*100, path_change_pct=(last_spp/first_spp-1)*100)


if __name__ == '__main__':
    scene, old, new, lease = sys.argv[1:]
    print(json.dumps(pair(scene, Path(old), Path(new), Path(lease).read_text()), indent=2))
