#!/usr/bin/env python3
"""Time full CPU renders and compare complete output files with a second build."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import time

from prepare import prepare

SCENES = ('relay', 'amber', 'zephyr', 'interior', 'garden')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def render(exe, src, dest, spp, env, counted):
    if counted:
        cmd = [exe, src, '1920', '1200', str(spp), dest]
    else:
        cmd = [
            exe, 'eval', src, '--device', 'cpu', '-W', '1920', '-H', '1200',
            '-s', str(spp), '--seed', '120', '--frame', '0', '--no-denoise',
            '--exposure', '0.35', '--look', 'agx-punchy', '--pathtrace', dest, '--json',
        ]
    start = time.perf_counter()
    stdout = subprocess.check_output(cmd, env=env)
    ms = (time.perf_counter() - start) * 1000
    result = json.loads(stdout)
    if counted:
        if (result['width'], result['height'], result['seed'], result['samples']) != (1920, 1200, 120, spp):
            raise ValueError(f'Unexpected counted mode for {src}')
        work = result['counts']
        for rays in ('closest', 'shadow'):
            c = work[rays]
            if not c['rays'] or not c['triangle_tests'] or sum(c['mask_popcount']) != c['nodes']:
                raise ValueError(f'Invalid {rays} counts for {src}')
        return {'work': work}
    info = result['artifacts'][0]['details']
    actual = tuple(info[k] for k in ('device', 'width', 'height', 'seed', 'requested_spp', 'denoiser'))
    if not result['ok'] or actual != ('cpu', 1920, 1200, 120, spp, 'none'):
        raise ValueError(f'Unexpected mode for {src}: {info}')
    return {'trace_ms': info['trace_ms'], 'render_ms': info['ms'], 'wall_ms': ms}


def run(args):
    root = args.out.resolve()
    scenes = root / 'scenes'
    prepare(scenes)
    programs = {'baseline': args.baseline.resolve(), 'candidate': args.candidate.resolve()}
    env = {k: v for k, v in os.environ.items() if not k.startswith(('NB_', 'HB_', 'NEOBLENDER_', 'RAYON_'))}
    env.update(NB_ADAPTIVE='0', NB_DISABLE_METAL='1', NB_DEVICE='cpu', NB_OIDN_DEVICE='cpu',
               NEOBLENDER_DAEMON='0', RAYON_NUM_THREADS=str(args.threads), NB_CACHE_DIR=str(root / 'cache'))
    rounds = 1 if args.counts else args.rounds
    data = {
        'binaries': {k: digest(p) for k, p in programs.items()},
        'width': 1920, 'height': 1200, 'spp': args.spp, 'workers': args.threads,
        'rounds': rounds, 'scenes': {},
    }
    for i in range(rounds):
        for j, scene in enumerate(SCENES):
            source = scenes / (scene + '.nb')
            saved = data['scenes'].setdefault(scene, {'input_sha256': digest(source), 'pairs': []})
            pair = {}
            order = list(programs)
            if (i + j) % 2:
                order.reverse()
            for key in order:
                # Never accept a stale image left behind by a previous process.
                target = root / f'{scene}-{key}.png'
                target.unlink(missing_ok=True)
                pair[key] = render(programs[key], source, target, args.spp, env, args.counts)
                image_hash = digest(target)
                if saved.setdefault('png_sha256', image_hash) != image_hash:
                    raise ValueError(f'Output changed on {scene}, pair {i + 1}, {key}')
            saved['pairs'].append(pair)
            if args.counts:
                equal = pair['baseline']['work'] == pair['candidate']['work']
                saved['same_work'] = equal
                if args.same_work and not equal:
                    raise ValueError(f'Traversal counts changed on {scene}')
                print(scene, image_hash, 'same work' if equal else 'different work', flush=True)
                for kind, work in pair['candidate']['work'].items():
                    rays = work['rays']
                    if rays:
                        few = sum(work['mask_popcount'][:2]) / work['nodes']
                        print(f'  {kind}  {work["nodes"]/rays:.3f} nodes, '
                              f'{work["triangle_tests"]/rays:.3f} triangles per ray, '
                              f'{few:.1%} of nodes have zero or one hit', flush=True)
            else:
                saved['paired_speedup'] = {
                    field: statistics.median(row['baseline'][field] / row['candidate'][field]
                                             for row in saved['pairs'])
                    for field in ('trace_ms', 'render_ms', 'wall_ms')
                }
                print(i + 1, scene, saved['paired_speedup'], flush=True)
            report = root / ('counts.json' if args.counts else 'times.json')
            report.write_text(json.dumps(data, indent=2) + '\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('baseline', type=Path)
    p.add_argument('candidate', type=Path)
    p.add_argument('out', type=Path, help='new directory for generated inputs, images and results')
    p.add_argument('--counts', action='store_true', help='compare walk_bvh4 examples instead of release CLIs')
    p.add_argument('--same-work', action='store_true', help='fail if traversal counters differ')
    p.add_argument('--spp', type=int, default=4)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--rounds', type=int, default=4)
    a = p.parse_args()
    if min(a.spp, a.threads, a.rounds) < 1:
        p.error('spp, threads and rounds must be positive')
    if a.same_work and not a.counts:
        p.error('--same-work requires --counts')
    if a.out.exists():
        p.error('choose a new output directory')
    run(a)
