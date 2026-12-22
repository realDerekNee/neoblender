"""Offline follow-up. Score each paired RGB8 observation from the predeclared frame set."""
import argparse
import csv
import itertools
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[3]/'bench/unified')]
from rescore import pixels, load, rect, measure, sha, write
import quality


SEEDS = [3391, 4483, 5653, 6571, 9103, 11311, 13669, 19373]
ARMS = ['baseline', 'candidate']
BLACK = '53237df10eaed8a93bd8e24c3d2010717875488db1041e5b3a5ffc585beed3a2'
LIGHT = '3d498bd4b84a0f20ab0c50deaaab54c5712442d5680433cf267e6d6da42a02ca'


def paired(rows, boxes):
    stats = []
    for box in boxes:
        sub = [v for v in rows if v['region'] == box[0]]
        d = np.array([v['candidate'] - v['baseline'] for v in sub])
        assert [v['seed'] for v in sub] == SEEDS
        # Descriptive exact sign-flip check. Not an equivalence test.
        p = sum(abs(d @ sign) >= abs(d.sum()) - 1e-10
                for sign in itertools.product((-1, 1), repeat=len(d))) / 2**len(d)
        def avg(key):
            return np.mean([v[key] for v in sub])
        def passes(key):
            return sum(v[key+'_pass'] for v in sub)
        stats.append(dict(region=box[0], n=len(d), rmse_cycles=avg('cycles'),
                          rmse_baseline=avg('baseline'), rmse_candidate=avg('candidate'),
                          delta_min=d.min(), delta_mean=d.mean(), delta_max=d.max(),
                          mean_pct=100*d.mean()/avg('baseline'), worse=int((d > 0).sum()),
                          sign_flip_two_sided=p, baseline_pass=passes('baseline'),
                          candidate_pass=passes('candidate'),
                          lost=sum(v['baseline_pass'] and not v['candidate_pass'] for v in sub),
                          gained=sum(v['candidate_pass'] and not v['baseline_pass'] for v in sub)))
    return stats


def score(args):
    ref = pixels(args.ref, '128ee6390b5e74f7f90211815ddf7b7c0da0ee9a4014dba0014a9a9647c50941')
    info = load(args.info)
    boxes = info['boxes']
    assert info['psnr']['full']['db'] > 40 and len(boxes) == 12
    assert ['lower_mid', 560, 544, 192, 64] in boxes and ['顶缘与控制条', 516, 55, 172, 129] in boxes
    shadow = ['shadow', 480, 608, 272, 96]
    assert shadow in boxes
    # Older mini reference used solely for an independent energy diagnostic.
    stamp = load(args.r15/'receipt.json')
    assert sha(args.r15/'common.npy') == stamp['linear']
    extra = np.load(args.r15/'common.npy', allow_pickle=False)
    controls = list(csv.DictReader((HERE.parent/'cycles-controls.csv').open()))
    black_ref = [float(a['mean']) for a in controls if a['case']=='blackbody' and a['device']=='GPU']
    assert len(black_ref) == 2
    binaries = {a['arm']:a['binary_sha256'] for a in csv.DictReader((HERE.parent/'shaders.csv').open())}
    log, results, devices = [], [], []
    for group in ['black', *SEEDS]:
        black = group == 'black'
        seed = 1709 if black else group
        flags = None
        crops = {}
        if not black:
            cx = args.run/f'cycles-{seed}.png'
            cy = pixels(cx)
            c = load(cx.with_suffix('.json'))
            assert c['sample_range'] == [seed, 32, 0, 32]
            assert c['adaptive'] and c['denoised'] and abs(c['threshold'] - 0.01) < 1e-7
            assert sha(cx.with_suffix('.f32')) == c['rgb_sha256']
            assert all(c['transport'][key] == info['transport'][key]
                       for key in ['view', 'rt', 'backend', 'res', 'saved'])
            assert c['transport']['backend'] == 'GPU' and c['transport']['rt'] == 'ON'
            devices.append(dict(seed=seed, raw=c['rgb_sha256'], image=sha(cx),
                                transport=c['transport'], sampling=c['sampling']))
        for side in ARMS:
            base = args.run/f'{group}-{side}'
            doc = load(base/'receipt.json')
            assert doc['binary'] == binaries[side] and doc['asset'] == (BLACK if black else LIGHT)
            assert doc['arm'] == side and doc['seed'] == seed
            flags = flags or doc['flags']
            assert flags == doc['flags'] and flags['SEED'] == str(seed)
            assert flags['NB_CORE_PACED'] == '1' and flags['NB_CORE_TRACE_PATHS'] == '65536'
            assert flags['NB_STILL_EXACT_GUIDES'] == flags['HB_STILL_EXACT_GUIDES'] == '0'
            ac = doc['camera']
            assert ac['estimator'] == 'cycles_half' and abs(ac['target'] - .01) < 1e-7
            assert ac['cap'] == 32 and ac['histogram'] == [0]*32 + [1280*720]
            raw, = base.glob('*.f32')
            assert sha(raw) == doc['file']
            film = np.fromfile(raw, '<f4').reshape(720,1280,3)
            assert np.isfinite(film).all()
            image = pixels(base/'agx.png')
            lines = (base/'native.log').read_text().splitlines()
            def receipts(k):
                return [json.loads(line.split(' ', 1)[1]) for line in lines if line.startswith(k+' ')]
            m = receipts('NB_METAL_COMMANDS')
            dn = receipts('NB_OIDN_COMMANDS')
            assert m and dn and all(t['valid'] for t in m+dn)
            assert 0 < max(t['max_ms'] for t in m) == doc['trace'] < 100
            assert 0 < max(t['max_ns']/1e6 for t in dn) == doc['oidn'] < 100
            assert doc['max_paths'] <= 65536 and any('batch 1,' in l for l in lines)
            avg = float(rect(film, shadow).mean(dtype=np.float64))
            target = np.mean(black_ref) if black else rect(extra,shadow).mean(dtype=np.float64)
            log.append(dict(material='blackbody' if black else 'original', seed=seed, side=side,
                            tiles=doc['tiles'], max_paths=doc['max_paths'],
                            trace_n=sum(t['count'] for t in m), trace_peak_ms=doc['trace'],
                            oidn_n=sum(t['count'] for t in dn), oidn_peak_ms=doc['oidn'],
                            linear_mean=avg, mini_ref=target, delta=avg-target,
                            display_rmse='' if black else measure(image,ref)['rmse'],
                            rgb=doc['file'], png=sha(base/'agx.png')))
            if not black:
                crops[side] = quality.crop_results(boxes, image, cy, ref)
        if not black:
            for x, y in zip(crops['baseline'], crops['candidate']):
                assert x['box'] == y['box'] and x['cycles_sse'] == y['cycles_sse']
                row = dict(seed=seed, region=x['box'][0], cycles=x['cycles_rmse'], cycles_edge=x['cycles_projection'])
                for side, v in zip(ARMS, (x, y)):
                    row[side] = v['neo_rmse']
                    row[side+'_edge'] = v['neo_projection']
                    row[side+'_pass'] = v['passed']
                results.append(row)
    stats = paired(results, boxes)
    write(args.out/'speaker-commands.csv', log)
    write(args.out/'speaker-regions.csv', results)
    write(args.out/'speaker-summary.csv', stats)
    (args.out/'cycles.json').write_text(json.dumps(devices,ensure_ascii=False,indent=2)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for opt in ('ref', 'info', 'r15', 'run', 'out'):
        p.add_argument('--'+opt, type=Path, required=True)
    score(p.parse_args())
