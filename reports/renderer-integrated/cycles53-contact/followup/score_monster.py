"""Recheck a single pre-registered patch using the combined and two independent linear references."""
import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[3]/'bench/unified')]
from rescore import load, pixels, rect, measure, sha, write


ROI = ['skin', 470, 587, 144, 136]
SHAPE = (1080, 1080, 3)


def references(refs):
    m = load(HERE.parent/'references.json')['monster']
    assert m['db'] > 40 and m['key'] == '500f05f8e7776682ced6283db4026dcb78e90aa889b71ea40db5836f0524a6b7'
    samples = m['checks']['samples']
    assert sum(s[-1] for s in samples[::2]) == sum(s[-1] for s in samples[1::2]) == 3584
    with np.load(refs/'monster.npz', allow_pickle=False) as z:
        a, b = (z[key].T.copy().view('<f8').reshape(SHAPE)/3584 for key in 'ab')
    combined = (a+b)*.5
    assert hashlib.sha256(combined.astype('<f4').tobytes()).hexdigest() == m['checks']['sha256']
    display = pixels(refs/'monster.png', m['display'])
    assert display.shape == SHAPE
    return {'AB':combined, 'A':a, 'B':b}, display


def evaluate(args):
    refs, display = references(args.refs)
    r = {k:rect(v, ROI) for k,v in refs.items()}
    frame = rect(display, ROI)
    witness = load(args.run/'witness.json')
    assert witness['source'] == '9463082f8d365ad8ae19c1ba86429deb3b532c5a2d0db0b9492c3c759f64d28d'
    assert witness['serial'] and witness['box']==ROI[1:] and witness['border']==[466,583,152,144]
    assert witness['src'] == '8c9aa0564f7f22a509ae2ac7ade55f118bcf88536a630b1bb56cae003b80301a'
    runs = witness['runs']
    assert [(v['side'],v['seed']) for v in runs] == [
        ('before',7927), ('after',7927), ('after',17431), ('before',17431)]
    binaries = {
        'before':'24eaa1a35ef0a8f493e05a45adb2a4e8cb6b53ede1c2ab3afafc45a40d426e1e',
        'after':'d82ffec40863597cc3cfeee0dda15fab547acc99d1125276adb9b015d828bb73'
    }
    assert witness['controls']=='59866716474fd6073e5b551e8dfb93486533e7b47612b1806ed5a5598b924243'
    assert witness['corners']=='a72234e12e3bc933707e713e985503f60a02edd39477e28e1a72bf0ceb2efda7'
    assert witness['view']['view']=='Filmic' and witness['view']['look']=='High Contrast'
    rows = []
    values = {}
    for rec in runs:
        side, seed = rec['side'], rec['seed']
        assert rec['binary']==binaries[side]
        assert rec['spp'] == 32 and rec['stamps'] > 0
        assert rec['device'] == runs[0]['device'] and rec['effective']==runs[0]['effective']
        assert rec['commands']['valid'] and 0 < rec['commands']['max_ms'] < 100
        assert rec['pixel_filter'] == 'BLACKMAN_HARRIS'
        path = args.run/f'{side}-{seed}.f32'
        assert sha(path)==rec['sha256'] and sha(path.with_suffix('.log'))==rec['trace']
        pixels32 = np.fromfile(path,dtype='<f4').reshape(136,144,3)
        assert np.isfinite(pixels32).all()
        film = args.run/'transport'/f'{side}-{seed}-0.film'
        buffer = np.fromfile(film,dtype='<f4').reshape(144,152,3,4)
        assert np.array_equal(buffer[4:-4,4:-4,0,:3]/32,pixels32)
        x = pixels32.astype('f8')
        values[(side,seed)] = x
        im = pixels(path.with_suffix('.png'))
        stats = measure(im,frame)
        info = dict(seed=seed,side=side,mean=x.mean(),n=x.size,film=sha(film))
        for key, ref in r.items():
            info[key+'_ref_mean'] = ref.mean()
            info[key+'_bias_pct'] = 100*(x.mean()/ref.mean()-1)
            info[key+'_linear_sse'] = np.sum((x-ref)**2)
            info[key+'_linear_rmse'] = np.sqrt(info[key+'_linear_sse']/x.size)
            info[key+'_linear_mae'] = np.abs(x-ref).mean()
        info.update(display_sse=stats['sse'],display_rmse=stats['rmse'],edge=stats['edge_projection'],
                    rgb=rec['sha256'],png=sha(path.with_suffix('.png')))
        rows.append(info)
    changes=[]
    for seed in (7927,17431):
        before, after = [next(v for v in rows if v['seed']==seed and v['side']==side)
                         for side in ('before','after')]
        delta=dict(seed=seed)
        for label in r:
            k = label+'_bias_pct'
            delta[label+'_abs_bias_change_pp'] = abs(after[k])-abs(before[k])
            for metric in ('_linear_rmse','_linear_mae'):
                k = label+metric
                delta[k+'_change'] = after[k]-before[k]
        delta.update(display_rmse_change=after['display_rmse']-before['display_rmse'],
                     edge_change=after['edge']-before['edge'])
        changes.append(delta)
    # Supplementary checks only. Estimate seed variability and report individual
    # channel errors to expose cancellation in the signed RGB average.
    channels=[]
    for side in ('before','after'):
        pair=np.stack([values[side,seed] for seed in (7927,17431)])
        for ch,key in enumerate(('R','G','B','RGB')):
            x,ref=(pair,r['AB']) if ch==3 else (pair[...,ch],r['AB'][...,ch])
            a,b=x
            variance=np.mean((a-b)**2)*.5
            cross=np.mean((a-ref)*(b-ref))
            mse=np.mean((x-ref)**2)
            assert np.isclose(mse,variance+cross,rtol=1e-12,atol=1e-15)
            channels.append(dict(side=side,channel=key,ref_mean=ref.mean(),mean=x.mean(),
                bias_pct=100*(x.mean()/ref.mean()-1),mse=mse,two_seed_variance=variance,
                cross_error=cross))
    write(args.out/'monster-channels.csv',channels)
    write(args.out/'monster.csv',rows)
    write(args.out/'monster-changes.csv',changes)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('run','refs','out'):
        p.add_argument('--'+k,type=Path,required=True)
    evaluate(p.parse_args())
