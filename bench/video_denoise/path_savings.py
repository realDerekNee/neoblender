"""Compare two per-frame path audits. Neither input needs the other run's renderer."""
import csv
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

from compare import BG, DIM, TEXT, OLD, NEW, label
from path_sheet import SHOTS, measure, rows


def plot(draw, a, b, top):
    left, width, height = 106, 950, 196
    limit = max(10., 10 * np.ceil(max(a.max(), b.max()) / 10))
    for tick in (0, .5, 1):
        y = top + (1-tick)*height
        draw.line((left, y, left+width, y), '#334155', 1)
        label(draw, left-16, y, f'{tick*limit:g}', 19, DIM, 'rm')
    for line, ink, radius in [(a, OLD, 4), (b, NEW, 2)]:
        points = [(left+i*width/(len(a)-1), top+height*(1-value/limit)) for i, value in enumerate(line)]
        draw.line(points, ink, radius, joint='curve')
        for x, y in points:
            draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=ink)
    for i in np.rint(np.linspace(0, len(a)-1, 5)).astype(int):
        label(draw, left+i*width/(len(a)-1), top+height+23, f'F{i:03}', 18, DIM, 'mm')


def map_colors(delta):
    # A signed square-root scale makes both reductions and increases visible.
    peak = np.max(np.abs(delta))
    base = np.array([36, 49, 64])
    hi = np.array([94, 227, 193])
    lo = np.array([255, 143, 96])
    t = np.sqrt(np.abs(delta) / max(1.e-6, peak))[..., None]
    rgb = base + t * (np.where((delta >= 0)[..., None], hi, lo) - base)
    return Image.fromarray(np.round(rgb).astype('uint8')), peak


def compare(previous, current, out):
    card = Image.new('RGB', (1736, 1032), BG)
    d = ImageDraw.Draw(card)
    label(d, 50, 61, '每像素实追的路径数    /    两段主要变更', 38)
    label(d, 50, 118, '左图包含基础采样和引导。右图只比较局部补采，按 64 × 64 块计算全片均值，青色减少，橙色增加。', 23, DIM)
    label(d, 1410, 62, '上轮', 28, OLD)
    label(d, 1545, 62, '本轮', 28, NEW)
    with (out / 'path-changes.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['scene', 'frame', 'before_kind', 'after_kind', 'before_spp', 'after_spp',
                         'saved_spp', 'prefix_and_guide_saved', 'observations_saved', 'repairs_saved'])
        for i, (scene, title) in enumerate(SHOTS.items()):
            ca, ga = measure(previous, scene)
            cb, gb = measure(current, scene)
            ta, tb = ca.sum(1), cb.sum(1)
            if ca.shape != cb.shape or ga.shape != gb.shape:
                raise ValueError(f'mismatched shot {scene}')
            fa, fb = (list(rows(root / (scene+'-paths.csv'))) for root in (previous, current))
            for frame, change in enumerate(ca-cb):
                if not all(int(r[frame]['frame']) == frame for r in (fa, fb)):
                    raise ValueError('invalid frame order')
                writer.writerow([scene, frame, fa[frame]['kind'], fb[frame]['kind'], ta[frame], tb[frame],
                                 change.sum(), change[:2].sum(), change[2:6].sum(), change[6:].sum()])
            if scene not in ('phone', 'fast'):
                continue
            top = 179 + i*415
            label(d, 50, top+23, title, 30)
            label(d, 348, top+23, f'{ta.mean():.2f}  →  {tb.mean():.2f} spp', 30)
            label(d, 1056, top+23, f'减少 {100*(1-tb.sum()/ta.sum()):.1f}%', 28, NEW, 'rm')
            plot(d, ta, tb, top+89)
            image, peak = map_colors(ga-gb)
            card.paste(image.resize((532, 300), Image.Resampling.NEAREST), (1146, top))
            label(d, 1146, top+334, f'色阶 ±{peak:.2f} spp    ·    平方根映射', 21, DIM)
    card.save(out / 'savings.png')


if __name__ == '__main__':
    compare(*map(Path, sys.argv[1:]))
