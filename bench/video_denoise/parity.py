"""Compare both renderers with the same independent frame. No time extrapolation.

Usage: python3 parity.py phone movie.mp4 still_dir raw_dir results
The inputs must all be 1080p and cover the whole shot. A negative delta
always fails. Render raw_dir with a different seed and no denoising.
"""
import csv
from pathlib import Path
import subprocess as sp
import sys

import numpy as np
from PIL import Image, ImageDraw

from compare import BG, DIM, H, NEW, OLD, SPECS, TEXT, W, label

REGIONS = {
    'phone': ('白机身右侧反光带', 1030, 310, 1100, 1040),
    'fast': ('栏杆、球面与地面倒影', 482, 280, 1438, 1050),
    'detail': ('刻槽与高光', 890, 244, 1533, 527),
}


def read(path):
    with Image.open(path) as im:
        assert im.size == (W, H), path
        return np.asarray(im.convert('RGB'), dtype=np.float32)


def score(err):
    mse = np.mean(err * err, dtype=np.float64)
    return 10 * np.log10(255**2 / mse) if mse else float('inf')


def curves(scene, rows, path):
    title, n, *_ = SPECS[scene]
    canvas = Image.new('RGB', (1800, 1030), BG)
    d = ImageDraw.Draw(canvas)
    label(d, 66, 68, title + '    /    静帧与视频逐帧验收', 38)
    label(d, 66, 129, '同一张独立高采样参考图，分别对照 64 spp 静帧和视频母版。下图低于零的帧未追平静帧。', 23, DIM)
    for i, (text, color) in enumerate([('独立静帧', OLD), ('时序视频', NEW)]):
        x = 1320 + i * 196
        d.line((x,65,x+38,65), color, 6)
        label(d,x+51,65,text,24,color)
    delta = np.array([r['delta_db'] for r in rows])
    for k, keys in enumerate([['still_db', 'video_db'], ['delta_db']]):
        top = 242 + k * 383
        caption = '全帧 PSNR   /   dB' if not k else '视频减去静帧   /   dB'
        label(d, 66, top-54, caption, 25)
        vals = np.array([[r[key] for r in rows] for key in keys])
        lo, hi = np.floor(vals.min()*2)/2, np.ceil(vals.max()*2)/2
        if k:
            lo, hi = min(-.25, lo), max(.25, hi)
        hi = max(hi, lo + .5)

        def pt(i, value):
            return (135+1590*i/(n-1),top+260-260*(value-lo)/(hi-lo))

        for v in np.linspace(lo, hi, 5):
            y = pt(0, v)[1]
            d.line((135,y,1725,y),'#2b3846',2)
            label(d,112,y,f'{v:.2f}',19,DIM,'rm')
        for i in range(0, n, 15 if n>100 else 2):
            x = pt(i, 0)[0]
            label(d, x, top+285, str(i), 19, DIM, 'mm')
        if k:
            d.line((pt(0,0),pt(n-1,0)), '#879bb5', 2)
        for series, color in zip(vals, [NEW] if k else [OLD,NEW]):
            points = [pt(i, v) for i, v in enumerate(series)]
            d.line(points, color, 4, joint='curve')
            if k:
                for v, (x, y) in zip(series, points):
                    d.ellipse((x-3,y-3,x+3,y+3), NEW if v>=0 else '#ff8f7d')
        if scene == 'phone':
            x = pt(107,0)[0]
            d.line((x,top,x,top+260),'#d9e5ef',1)
            label(d,x,top-19,'F107',19,TEXT,'mm')
    label(d, 65, 976, f'达标 {sum(delta>=0)} / {n} 帧         差值中位数 {np.median(delta):+.3f} dB         最低 F{delta.argmin():03}   {delta.min():+.3f} dB',24)
    canvas.save(path)


def metrics(index, video, still, ref, rect, previous):
    x0, y0, x1, y1 = rect
    err, control = video - ref, still - ref
    row = {'frame': index, 'still_db': score(control), 'video_db': score(err),
           'still_crop_db': score(control[y0:y1,x0:x1]), 'video_crop_db': score(err[y0:y1,x0:x1])}
    row['delta_db'] = row['video_db'] - row['still_db']
    row['crop_delta_db'] = row['video_crop_db'] - row['still_crop_db']
    # Same mask as physics-audit P8. Neither estimate can remove a difficult
    # pixel from consideration by blurring it. An exact hold may be empty.
    mask = None if previous is None else np.max(abs(ref - previous[2]), axis=-1) > 16
    row['moving_pixels'] = 0 if mask is None else int(mask.sum())
    for j, (key, residual) in enumerate([('video', err), ('still', control)]):
        diff = None if previous is None else residual - previous[j]
        row[key + '_temporal_rmse'] = None if diff is None else np.sqrt(np.mean(diff*diff, dtype=np.float64))
        row[key + '_moving_mae'] = np.mean(abs(residual[mask]), dtype=np.float64) if row['moving_pixels'] else None
    return row, (err, control, ref)


def failed(row):
    return (row['delta_db'] < 0 or row['crop_delta_db'] < 0
            or row['frame'] > 0 and row['video_temporal_rmse'] > row['still_temporal_rmse']
            or row['moving_pixels'] > 0 and row['video_moving_mae'] > row['still_moving_mae'])


def evaluate(scene, movie, still_dir, raw_dir, dest):
    _, count, *_ = SPECS[scene]
    dest.mkdir(parents=True, exist_ok=True)
    _, x0, y0, x1, y1 = REGIONS[scene]
    rows = []
    previous = None
    with sp.Popen(['ffmpeg', '-loglevel', 'error', '-threads', '2', '-i', movie,
                   '-pix_fmt', 'rgb24', '-f', 'rawvideo', '-'], stdout=sp.PIPE) as p:
        for index in range(count):
            raw = p.stdout.read(W*H*3)
            assert len(raw) == W*H*3, f'missing frame {index}'
            video = np.frombuffer(raw,np.uint8).reshape(H,W,3).astype(np.float32)
            ref = read(raw_dir / f'{index:03}.png')
            still = read(still_dir / f'{index:03}.png')
            row, previous = metrics(index, video, still, ref, (x0, y0, x1, y1), previous)
            rows.append(row)
        extra = p.stdout.read()
        assert not extra and p.wait()==0, 'unexpected frame count or decode error'
    with (dest / f'{scene}-parity.csv').open('w',newline='') as out:
        writer = csv.DictWriter(out,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    curves(scene, rows, dest / f'{scene}-parity.png')
    return rows


if __name__ == '__main__':
    data = evaluate(sys.argv[1],*map(Path,sys.argv[2:]))
    failures = [r['frame'] for r in data if failed(r)]
    print(f'{len(data)-len(failures)}/{len(data)} passed. Failed one or more gates: {failures}')
    sys.exit(int(bool(failures)))
