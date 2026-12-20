"""CPU development check for panel sampling. Does not open the holdout or report speeds."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from blind import canonical, load, put
from blind_score import LIMITS, norm
from build import build, work
from fixtures import build as fixtures
from holdout import cycles, BLENDER
from many_dev import cases, recipes, SEEDS
from profiles import BASE, PROFILES


def simulate(d, revisions, blender):
    d.mkdir(parents=True, exist_ok=False)
    for group in ('cycles', 'reference'):
        cycles(d/group, dict(cases=cases(group == 'reference'), cycles={**BASE, **PROFILES['product']},
                             metal=False, repeats=0), blender)
    for name, sha in zip(('before', 'after'), revisions, strict=True):
        dst = d/name
        dst.mkdir()
        binary = 'panels-' + hashlib.sha256(str(dst).encode()).hexdigest()[:16]
        with (work/'accept.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            adapter = build(binary, revision=sha)
        put(dst/'build.json', dict(revision=(work/(binary+'.sha')).read_text().strip(),
                                   adapter=adapter, sha256=hashlib.sha256((work/binary).read_bytes()).hexdigest()))
        put(dst/'inputs.json', dict(fixtures(), cases=cases()))
        env = {k:v for k,v in os.environ.items() if not k.startswith(('NB_', 'HB_'))}
        env.update(RAYON_NUM_THREADS='3')
        with (dst/'data.jsonl').open('w') as f, (dst/'err.log').open('w') as log:
            subprocess.run([work/binary, dst/'inputs.json', dst, 'cpu'],
                           stdout=f, stderr=log, check=True, env=env)


def validate(folder, neo=False, truth=False):
    expected = cases(truth)
    if neo:
        plan = load(folder/'inputs.json')
        lines = [json.loads(line) for line in (folder/'data.jsonl').read_text().splitlines()]
        meta = [r for r in lines if 'name' in r]
        actual = {r['name']:r for r in meta}
        if len(meta) != len(actual):
            raise ValueError('Duplicate film')
    else:
        plan, actual = load(folder/'plan.json'), load(folder/'actual.json')
        if plan['cycles'] != {**BASE, **PROFILES['product']} or plan['metal'] or plan['repeats']:
            raise ValueError('Expected CPU Cycles in product mode')
    if canonical(plan['cases']) != canonical(expected) or set(actual) != set(expected):
        raise ValueError(f'Unexpected cases: {folder}')
    result = {}
    for key, recipe in expected.items():
        meta = actual[key]
        frame = np.fromfile(folder/(key+'.f32'), dtype='<f4').reshape(recipe['h'], recipe['w'], 3).astype(float)
        if not np.isfinite(frame).all() or frame.mean() <= 0.:
            raise ValueError('Invalid film')
        if neo:
            if (meta['device'], meta['denoiser'], meta['seed'], meta['spp']) != (
                    'cpu', 'none', recipe['seed'], recipe['spp']):
                raise ValueError('Unexpected probe settings')
        elif (meta['settings'] != dict(plan['cycles'], samples=recipe['spp'], seed=recipe['seed'])
              or meta['devices'] or not np.isclose(meta['mean'], frame.mean(), rtol=1e-6, atol=0)):
            raise ValueError('Cycles settings or film mismatch')
        result[key] = frame
    return result


def compare(d, before, after):
    ref = validate(d/'reference', truth=True)
    baseline = validate(d/'cycles')
    engines = {k: validate(d/k, neo=True) for k in (before, after)}
    for name, _ in recipes():
        target = (ref[name+'_0'] + ref[name+'_1']) / 2
        for j, seed in enumerate(SEEDS):
            key = f'{name}_{j}'
            noise = norm(baseline[key] - target) / norm(target)
            for engine, frames in engines.items():
                frame = frames[key]
                error = norm(frame - target) / norm(target)
                yield dict(scene=name, seed=seed, engine=engine, cycles_nrmse=noise, nrmse=error,
                           excess=error-noise, energy=frame.mean()/target.mean()-1,
                           cycles_energy=baseline[key].mean()/target.mean()-1,
                           relative_noise_pass=error-noise <= LIMITS['excess'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--render', nargs=2, metavar=('OLD_SHA','NEW_SHA'))
    parser.add_argument('--names', nargs=2, default=('before', 'after'))
    parser.add_argument('--blender', default=BLENDER)
    args = parser.parse_args()
    if args.render:
        simulate(args.folder.resolve(), args.render, args.blender)
    data = list(compare(args.folder, *args.names))
    with (args.folder/'development.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    for engine in args.names:
        subset = [r for r in data if r['engine'] == engine]
        print(engine, sum(r['relative_noise_pass'] for r in subset), '/', len(subset),
              'max excess (pp)', round(100*max(r['excess'] for r in subset), 5),
              'mean signed energy (%)', round(100*np.mean([r['energy'] for r in subset]), 6))
    raise SystemExit(int(any(not r['relative_noise_pass'] for r in subset)))
