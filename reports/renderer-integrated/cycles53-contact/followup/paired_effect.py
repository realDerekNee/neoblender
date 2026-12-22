"""Separate the fixed-reference residual of the eight-seed mean from observed frame variance."""
import argparse
from pathlib import Path
import numpy as np

from score_speaker import ARMS, SEEDS, load, pixels, rect, sha, write


def evaluate(a):
    data = load(a.info)
    sources = {
        'official': pixels(a.ref, data['display']),
        'lane-0': pixels(a.ref.with_name('reference-0.png'),
                         '3aa27d006ebb640fe585c2e75939595618dcd2cda83c24b7ad677263ff05433c'),
        'lane-1': pixels(a.ref.with_name('reference-1.png'),
                         'ff47dcae735bd8dcd23bd02991712a825f75e7280383de559aae96c270448b00'),
    }
    aux = load(a.r15/'receipt.json')
    assert aux['row']['blender'] == '5.3.0' and aux['row']['device'] == 'METAL' and aux['args']['spp'] == 8192
    assert sha(a.r15/'common.npy') == aux['linear']
    sources['mini-8192'] = pixels(a.r15/'common.png', aux['png'])
    linear = np.load(a.r15/'common.npy', allow_pickle=False)
    ims, rgb = {}, {}
    for side in ARMS:
        ims[side] = []
        rgb[side] = []
        for seed in SEEDS:
            base = a.run/f'{seed}-{side}'
            path, = base.glob('*.f32')
            assert sha(path) == load(base/'receipt.json')['file']
            ims[side].append(pixels(base/'agx.png'))
            rgb[side].append(np.memmap(path, mode='r', dtype='<f4', shape=(720,1280,3)))
    rows = []
    for box in data['boxes']:
        for field, ref in [*sources.items(), ('mini-linear-8192',linear)]:
            pair = []
            for side in ARMS:
                images = rgb if field=='mini-linear-8192' else ims
                err = np.array([rect(im,box) for im in images[side]], dtype='f8') - rect(ref, box)
                # Population denominator N ensures the exact finite-sample identity.
                mean = err.mean(axis=0)
                mean_mse = (mean**2).mean()
                within = ((err-mean)**2).mean()
                mse = (err**2).mean()
                assert np.isclose(mse, mean_mse+within, rtol=1.e-11, atol=1.e-15)
                pair.append((err.mean(),mean_mse,within,mse,np.mean(err**2,axis=(1,2,3))**.5))
            b,c = pair
            d = c[4]-b[4]
            rows.append(dict(region=box[0],ref=field,items=len(SEEDS),delta_mean_rmse=d.mean(),
                             worse=int((d>0).sum()),baseline_mean_error=b[0],candidate_mean_error=c[0],
                             delta_mse_mean_frame=c[1]-b[1],delta_mse_within=c[2]-b[2],delta_mse=c[3]-b[3]))
    write(a.out/'speaker-effects.csv',rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for opt in ('ref','info','r15','run','out'):
        p.add_argument('--'+opt,type=Path,required=True)
    evaluate(p.parse_args())
