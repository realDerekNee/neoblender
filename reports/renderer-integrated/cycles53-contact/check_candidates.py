"""Score fixed regions in saved diagnostic renders. No timings or cross-device scores."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np

from rescore import load, measure, pixels, rect, sha, write

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/'bench/unified'))
import quality


def compare(a):
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    trial = a.archive/'speaker_light/000'
    baseline = a.r15/'common.npy'
    stamp = load(a.r15/'receipt.json')
    assert sha(baseline) == stamp['linear']
    high = np.load(baseline, allow_pickle=False)
    display = pixels(a.r15/'common.png', stamp['png'])
    ref = pixels(trial/'reference.png', '128ee6390b5e74f7f90211815ddf7b7c0da0ee9a4014dba0014a9a9647c50941')
    binaries = {r["arm"]: r["binary_sha256"] for r in csv.DictReader((Path(__file__).parent / "shaders.csv").open())}
    per_rect, per_frame = [], []
    for seed in [365, 2027, 7919, 1709, 8867, 3209]:
        row = load(trial/f'seed-{seed}.json')
        boxes = [c['box'] for c in row['crops']]
        assert len(boxes) == 12 and ['shadow', 480, 608, 272, 96] in boxes
        cy = pixels(trial/f'cycles-{seed}.png', row['display'][f'cycles-{seed}.png'])
        original = pixels(trial/f'neo-{seed}.png', row['display'][f'neo-{seed}.png'])
        prior = pixels(a.archive/f'r2-{seed}.png')
        flags = None
        for arm in a.arms:
            folder = a.run/f'{arm}-{seed}'
            receipt = load(folder/'receipt.json')
            assert (receipt['scene'], receipt['seed'], receipt['arm']) == ('speaker_light', seed, arm)
            camera, = receipt['camera']
            assert camera['estimator'] == 'cycles_half' and abs(camera['target'] - .01) < 1e-8
            assert camera['cap'] == 32 and camera['histogram'] == [0]*32 + [1280*720]
            assert receipt['asset'] == '3d498bd4b84a0f20ab0c50deaaab54c5712442d5680433cf267e6d6da42a02ca'
            assert receipt['binary'] == binaries[arm]
            if flags is None:
                flags = receipt['flags']
            assert flags == receipt['flags'] and flags["SEED"] == str(seed)
            assert flags["NB_STILL_EXACT_GUIDES"] == flags["HB_STILL_EXACT_GUIDES"] == "0"
            assert 0 < receipt['trace'] < 100 and 0 < receipt['oidn'] < 100
            f = folder/'speaker_light_32spp.f32'
            assert sha(f) == receipt['file']
            linear = np.fromfile(f, '<f4').reshape(720,1280,3)
            img = pixels(folder/'agx.png')
            assert np.isfinite(linear).all() and img.shape == ref.shape == high.shape
            crop = quality.crop_results(boxes, img, cy, ref)
            for c in crop:
                box = c['box']
                per_rect.append(dict(arm=arm, seed=seed, region=box[0], trial=measure(rect(original,box),rect(ref,box))['rmse'],
                                     previous=measure(rect(prior,box),rect(ref,box))['rmse'],
                                     rmse=c['neo_rmse'], bias=measure(rect(img,box),rect(ref,box))['bias'],
                                     cycles=c['cycles_rmse'], edge=c['neo_projection'],
                                     cycles_edge=c['cycles_projection'], both=c['passed']))
            key, = [r for r in crop if r['box'][0]=='shadow']
            b = key['box']
            stat = quality.score(linear, high)
            frame = measure(img,ref)
            per_frame.append(dict(arm=arm,seed=seed,linear_rgb_sha256=receipt['file'],
                                  png_sha256=sha(folder/'agx.png'),archive_identical=receipt['file']==row['sha256'][0],
                                  trace_ms=receipt['trace'],oidn_ms=receipt['oidn'],
                                  shadow_rmse=key['neo_rmse'],cycles_rmse=key['cycles_rmse'],
                                  shadow_signed=measure(rect(img,b),rect(ref,b))['bias'],
                                  full_rmse=frame['rmse'], full_sse=frame['sse'],shadow_sse=key['neo_sse'],
                                  details=sum(r['passed'] for r in crop),
                                  vs8192_shadow_rmse=measure(rect(img,b),rect(display,b))['rmse'],
                                  vs8192_shadow_linear=float((rect(linear,b)-rect(high,b)).mean(dtype=np.float64)),
                                  vs8192_full_noise_pct=stat['noise_pct'],vs8192_full_bias_pct=stat['bias_pct']))
    write(out/'diagnostics.csv',per_frame)
    write(out/'regions.csv',per_rect)
    for arm in a.arms:
        rows=[r for r in per_frame if r['arm']==arm]
        print(arm, [round(r['shadow_rmse'],5) for r in rows], 'pooled', (sum(r['shadow_sse'] for r in rows)/(6*96*272*3))**0.5,
              'linear',np.mean([r['vs8192_shadow_linear'] for r in rows]),'details',sum(r['details'] for r in rows))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('archive','r15','run','out'):
        p.add_argument('--'+arg, required=True, type=Path)
    p.add_argument('arms',nargs='+')
    compare(p.parse_args())
