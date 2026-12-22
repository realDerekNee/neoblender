"""Check the reference bytes rather than inferring a renderer from the testing host."""
import argparse
import csv
from pathlib import Path

import numpy as np

from rescore import pixels, sha, write


def verify(root, speed, dest):
    files = []
    src = speed/'r1'
    stable = {}
    for row in csv.DictReader((src/'sources.csv').open()):
        name = row['scene']
        path = {'phone_dark':'r12', 'perfume_glass':'r11', 'speaker_light':'r15'}.get(name)
        if path is None:
            continue
        folder = root/path/'references'/name
        raw = folder/'common.npy'
        assert row['reference_sha'] == sha(raw)
        stable[name] = pixels(folder/'common.png', row['reference_png_sha'])
        files.append(dict(report="lagging-speed/r1/sources.csv",scene=name,archive=str(raw.relative_to(root)),
                          linear=sha(raw),display=row['reference_png_sha']))
    raw = root/'r16/water/water/raw/linear.npy'
    assert sha(raw) in (speed/'r2/METHOD.md').read_text()
    files.append(dict(report="lagging-speed/r2/METHOD.md",scene="water",archive=str(raw.relative_to(root)),
                      linear=sha(raw),display=""))
    boxes = {'inside':(591,354,703,486), 'edge':(700,277,785,489), 'reflection':(495,516,785,720)}
    targets = {'inside':(619,393,678,462),'edge':(710,304,775,475),'reflection':(495,525,785,720)}
    results = []
    for variant in csv.DictReader((src/'crops.csv').open()):
        tag = variant['tag']
        review = [v for v in csv.DictReader((src/f'{tag}-review.csv').open()) if not v['label'].startswith('Base ')]
        for roi,(x,y,x1,y1) in boxes.items():
            sheet = pixels(src/f'{tag}-{roi}.png')
            height, width = y1-y,x1-x
            cell = max(170,2*width)+6
            assert sheet.shape == (2*height+40,5*cell,3)
            frames = []
            for i in range(5):
                x0 = i*cell+(cell-2*width)//2
                original = sheet[36:36+2*height,x0:x0+2*width]
                im = original[::2,::2]
                assert np.array_equal(original, im.repeat(2,0).repeat(2,1))
                frames.append(im)
            assert np.array_equal(frames[0],stable['perfume_glass'][y:y1,x:x1])
            l,t,r,b = targets[roi]
            for im, rec in zip(frames[1:],review,strict=True):
                ref = stable['perfume_glass'][t:b,l:r]
                delta = im[t-y:b-y,l-x:r-x].astype(float)-ref
                mae = float(abs(delta).mean())
                column = dict(inside='dark_mae', edge='right_mae', reflection='reflection_mae')[roi]
                assert abs(mae-float(rec[column])) < 1e-10
                results.append(dict(group=tag, arm=rec['label'], region=roi, mae=mae,
                                    rmse=float(np.mean(delta**2)**0.5), mean=float(delta.mean())))
    write(dest/'legacy-sources.csv',files)
    write(dest/'perfume-r1.csv',results)
    print(len(files),'exact source matches,',len(results),'patches checked')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root',type=Path)
    ap.add_argument('speed',type=Path)
    ap.add_argument('dest',type=Path)
    args=ap.parse_args()
    verify(args.root,args.speed,args.dest)
