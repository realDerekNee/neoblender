"""Measure aligned 4x4 pixel patches and show the complete beauty at exactly 2x."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def agx(film, exposure=0):
    scratch = Path(os.environ['AGX_SCRATCH'])
    result = subprocess.run([scratch/'agx', str(exposure)], check=True,
                            input=np.asarray(film, dtype='<f4').tobytes(), stdout=subprocess.PIPE)
    return np.frombuffer(result.stdout, np.uint8).reshape(film.shape)


def font(size):
    return ImageFont.truetype(os.getenv('AUDIT_FONT', '/System/Library/Fonts/Hiragino Sans GB.ttc'),size)


def paste(page, img, x, y, factor):
    pic = Image.fromarray(img)
    page.paste(pic.resize((factor*pic.width, factor*pic.height), Image.Resampling.NEAREST), (x, y))


def delta(pair):
    return pair[1].astype(float)-pair[0].astype(float)


def blocks(d):
    h,w,c = d.shape
    return (d @ [.2126,.7152,.0722]).reshape(h//4,4,w//4,4).mean((1,3))


def measure(original, high):
    low, raw = blocks(delta(original)), blocks(delta(high))
    same = (np.sign(low) == np.sign(raw)) & (abs(low)>=4) & (abs(raw)>=4)
    return dict(beauty_avg=low.mean(), raw_avg=raw.mean(), beauty_abs95=np.percentile(abs(low),95),
                raw_abs95=np.percentile(abs(raw),95), blocks=int(same.sum()), total=same.size,
                consistent_pct=100*same.mean(), visible=bool(same.mean()>=.1))


def read(root, key):
    data = []
    for side in ['legacy','product']:
        folder = root/side
        scene = json.loads((folder/'inputs.json').read_text())['cases'][key]
        film = np.fromfile(folder/(key+'.f32'), '<f4').reshape(scene['h'], scene['w'], 3)
        assert np.isfinite(film).all()
        data.append(film)
    return np.stack(data)


def render(root, device):
    folders = [root/device,root/'raw512']
    cases = list(json.loads((folders[1]/'legacy/inputs.json').read_text())['cases'])
    denoisers = {item['denoiser'] for variant in ('legacy','product')
                 for row in (folders[0]/variant/'data.jsonl').read_text().splitlines()
                 if 'denoiser' in (item:=json.loads(row))}
    if len(denoisers)!=1 or 'none' in denoisers:
        raise ValueError('Check both actual denoising paths')
    denoiser = denoisers.pop()
    rows = []
    for key in cases:
        low,high = [read(folder,key) for folder in folders]
        assert low.shape == high.shape
        for exposure in ([0,-6] if key=='clamp100' else [0,6] if key=='port2' else [0]):
            a,b = agx(np.stack((low,high)), exposure)
            stats = measure(a,b)
            rows.append(dict(case=key,device=device,denoiser=denoiser,exposure=exposure,**stats))
            w,h = a.shape[2]*2,a.shape[1]*2
            gap,margin = 16,28
            page = Image.new('RGB',(2*w+gap+2*margin,2*h+200),'#141b24')
            draw = ImageDraw.Draw(page)
            draw.text((margin,14), f'{key}    ·    AgX  {exposure:+d} EV    ·    200%',font=font(21),fill='white')
            for j,pair in enumerate([a,b]):
                y = 78+j*(h+42)
                for i,(name,img) in enumerate(zip(['旧档','新档'],pair)):
                    x = margin+i*(w+gap)
                    label = [f'12 spp  /  {device.upper()} + {denoiser.upper()}','512 spp  /  CPU 原始图'][j]
                    draw.text((x,y-27),name+'    '+label,font=font(15),fill='#acbfcb')
                    paste(page,img,x,y,2)
            draw.text((margin,page.height-59),'同向变化 ≥ 4 级的区域    %.1f%%    ·    4 × 4 原始像素一块' % stats['consistent_pct'],
                      font=font(16),fill='#75dbcb')
            draw.text((margin,page.height-33),'完整成片  /  相同显示变换与曝光  /  最近邻放大',font=font(14),fill='#acbfcb')
            page.save(folders[0]/(key+('_minus6' if exposure<0 else '_plus6' if exposure>0 else '')+'_200.png'))
    with (root/(device+'.csv')).open('w') as stream:
        writer=csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    render(Path(sys.argv[1]),sys.argv[2])
