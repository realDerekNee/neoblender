"""Summarize the spatial and temporal allocation of traced paths for the four shots."""
import csv
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

from compare import BG, DIM, TEXT, label

SHOTS = {'phone': '多色手机', 'fast': '红球过栏杆', 'detail': '拉丝金属盘', 'p8': 'P8 遮挡'}
TIERS = {
    'phone': (('轮廓', '亮面邻区', '白色平面', '其他平面'), ('遮挡边与高光', '低档测光', '斜面', '半影与亮面圆角')),
    'fast': (('运动轮廓与露出', '运动表面', '曲面与强反射', '反射接收面'), ()),
    'detail': (('细节观测',), ('局部补采',)),
    'p8': (('运动与轮廓',), ()),
}
PALETTE = ['#758da8', '#b295ed', '#52c7b8', '#dbb251', '#5699e2', '#bd85ac',
           '#f38660', '#f6e2a3', '#4da3a2', '#bc607b']


def rows(path):
    with path.open() as stream:
        yield from csv.DictReader(stream)


def measure(root, scene):
    plan = list(rows(root / f'{scene}-paths.csv'))
    w, h = (192, 128) if scene == 'p8' else (1920, 1080)
    costs = np.zeros((len(plan), 10))
    grid = np.zeros(((h+63)//64, (w+63)//64))
    for i, item in enumerate(plan):
        if int(item['frame']) != i:
            raise ValueError('incomplete frame series')
        costs[i, :2] = int(item['prefix_paths']), int(item['guide_paths'])
        offset = 2 if item['kind'] == 'key' else 6
        costs[i, offset:offset+4] = [int(item[f'extra{k}']) for k in range(4)]
        if costs[i].sum() != int(item['total']):
            raise ValueError('unattributed paths')
    for item in rows(root / f'{scene}-tiles.csv'):
        y, x = int(item['y'])//64, int(item['x'])//64
        grid[y, x] += sum(int(item[f'extra{k}']) for k in range(4))/int(item['pixels'])
    return costs/(w*h), grid/len(plan)


def sheet(root):
    image = Image.new('RGB', (1820, 1720), BG)
    draw = ImageDraw.Draw(image)
    label(draw, 48, 62, '每像素实际追踪的相机路径', 40)
    label(draw, 48, 121, '左图按帧叠加基础、引导和各类补采，纵轴为 spp。右图只画补采，按 64 × 64 像素块取全片平均，各镜头单独标尺。', 24, DIM)
    summary = []
    for index, (scene, title) in enumerate(SHOTS.items()):
        counts, grid = measure(root, scene)
        y = 167 + index*386
        total = counts.sum(1)
        peak = total.argmax()
        label(draw, 48, y+18, f'{title}    ·    平均 {total.mean():.2f}    /    最高 {total[peak]:.2f}  F{peak}', 29)
        x0, y0, w, h = 107, y+270, 1060, 193
        cap = np.ceil(total.max()/10)*10
        for tick in (0, .5, 1):
            v = y0 - tick*h
            draw.line((x0, v, x0+w, v), '#334155', 1)
            label(draw, x0-13, v, f'{cap*tick:g}', 18, DIM, 'rm')
        for i, sample in enumerate(counts):
            left = x0+w*i/len(counts)
            right = x0+w*(i+1)/len(counts)-1
            v = y0
            for cost, color in zip(sample, PALETTE):
                if cost > 0:
                    draw.rectangle((left, v-cost*h/cap, right, v), fill=color)
                    v -= cost*h/cap
        for i in np.linspace(0, len(counts)-1, 6).astype(int):
            label(draw, x0+w*(i+.5)/len(counts), y0+20, str(i), 18, DIM, 'mm')
        names = ['基础', '引导', '','','','', '','','','']
        for begin, group in zip((2, 6), TIERS[scene]):
            names[begin:begin+len(group)] = group
        k = 0
        for tier, amount in enumerate(counts.mean(0)):
            if not amount:
                continue
            name = names[tier] or f'队列 {tier}'
            summary.append(dict(scene=scene, category=name, spp=amount, percent=100*amount/total.mean(),
                                peak_frame=int(counts[:, tier].argmax()), peak_spp=counts[:, tier].max()))
            x, v = 44+235*(k%5), y0+57+31*(k//5)
            draw.rectangle((x, v-7, x+14, v+7), fill=PALETTE[tier])
            label(draw, x+22, v, f'{name}  {amount:.2f}', 18)
            k += 1
        z = np.sqrt(grid/max(grid.max(), 1e-9))
        lo, hi = np.array([30, 49, 68]), np.array([255, 184, 92])
        cells = lo + (hi-lo)*z[..., None]
        size = (440, 294) if scene == 'p8' else (524, 294)
        image.paste(Image.fromarray(cells.astype('uint8')).resize(size, Image.Resampling.NEAREST), (1240, y+6))
        label(draw, 1240, y+332, f'从暗到亮    0 – {grid.max():.1f} spp    ·    平方根色阶', 20, DIM)
    image.save(root/'paths.png')
    with (root/'components.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


if __name__ == '__main__':
    sheet(Path(sys.argv[1]))
