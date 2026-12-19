"""Plot the regional and temporal vetoes with identical sign conventions."""
import csv
import sys
from pathlib import Path

from PIL import Image, ImageDraw

from compare import BG, DIM, NEW, TEXT, label

RED = '#ff897f'


def plot(folder):
    canvas = Image.new('RGB', (1820, 1220), BG)
    d = ImageDraw.Draw(canvas)
    label(d, 55, 60, '逐帧验收    /    局部画质和时间稳定性', 37)
    label(d, 55, 117, '每个点对应一帧或一对相邻帧。零线上方追平静帧，红色点未通过。没有运动像素的帧对留空。', 23, DIM)
    for i, (scene, title) in enumerate([('phone', '手机扫光'), ('fast', '红球过栏杆'),
                                        ('detail', '金属盘'), ('p8', 'P8 投影')]):
        with (folder / f'{scene}-parity.csv').open() as f:
            rows = list(csv.DictReader(f))
        y = 250 + i*240
        label(d, 50, y+60, title, 24, TEXT)
        for j, (key, name) in enumerate([('crop_delta_db', '局部 PSNR    视频减静帧   /   dB'),
                                          ('moving_mae', '运动区 MAE    静帧减视频'),
                                          ('temporal_rmse', '时间 RMS    静帧减视频')]):
            x = 273+525*j
            if i == 0:
                label(d, x-6, 181, name, 23)
            vals = {int(r['frame']): (float(r[key]) if j == 0 else
                                      float(r['still_'+key]) - float(r['video_'+key]))
                    for r in rows if j == 0 or r['video_'+key]}
            lo, hi = min(0., min(vals.values())), max(0., max(vals.values()))
            margin = max(.001, (hi-lo)*.08)
            scale = (hi-lo+margin*2)
            def point(f, v):
                return x+433*f/(len(rows)-1), y+143*(hi+margin-v)/scale
            d.rectangle([x, y, x+433, y+143], '#152331')
            d.line([point(0,0.), point(len(rows)-1,0.)], '#879bb5', 2)
            for n in [0, (len(rows)-1)//2, len(rows)-1]:
                label(d, point(n,0.)[0], y+165, str(n), 16, DIM, 'mm')
            for f, value in vals.items():
                pos = point(f, value)
                if f-1 in vals:
                    d.line([point(f-1, vals[f-1]), pos], '#7089a0', 2)
                a,b = pos
                radius = 2 if len(rows)>100 else 4
                d.ellipse((a-radius,b-radius,a+radius,b+radius),NEW if value >= 0 else RED)
            worst = min(vals, key=vals.get)
            count = sum(v >= 0 for v in vals.values())
            label(d, x, y+197, f'{count} / {len(vals)}    最低 F{worst:03}    {vals[worst]:+.3f}',
                  20, NEW if count == len(vals) else RED)
            for v in (lo,hi):
                label(d, x-11, point(0,v)[1], f'{v:+.2f}', 16, DIM, 'rm')
    canvas.save(folder / 'regions.png')


if __name__ == '__main__':
    plot(Path(sys.argv[1]))
