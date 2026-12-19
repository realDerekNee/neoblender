"""Compare two measured runs under the same references, without re-encoding.

python3 bench/video_denoise/compare_rounds.py previous_dir current_dir
Positive margins are better for all metrics. Absent comparisons stay blank.
"""
import csv
import math
from pathlib import Path
import sys

from PIL import Image, ImageDraw

from compare import BG, DIM, NEW, OLD, TEXT, label

COLUMNS = ('full_db', 'crop_db', 'motion_mae', 'temporal_rms')
HEADINGS = ('全图  ·  dB', '裁切  ·  dB', '运动 MAE', '时间 RMS')
SCENES = {'phone': '多色手机', 'fast': '红球与倒影', 'detail': '金属细槽', 'p8': 'P8 移动投影'}


def margins(row):
    def gap(key, sign=1):
        still, video = (row[f'{source}_{key}'] for source in ('still', 'video'))
        if not still and not video:
            return None
        value = sign * (float(video) - float(still))
        if not math.isfinite(value):
            raise ValueError(f'invalid {key} on frame {row["frame"]}')
        return value

    return (gap('db'), gap('crop_db'), gap('moving_mae', -1), gap('temporal_rmse', -1))


def series(directory, scene):
    with (directory / f'{scene}-parity.csv').open() as file:
        return list(csv.DictReader(file))


def paired(previous, current, scene):
    old, new = (series(path, scene) for path in (previous, current))
    if len(old) != len(new) or len(old) < 2:
        raise ValueError(f'frame count mismatch for {scene}')
    controls = ['still_db', 'still_crop_db', 'still_moving_mae', 'still_temporal_rmse', 'moving_pixels']
    for i, (before, after) in enumerate(zip(old, new)):
        if int(before['frame']) != i or int(after['frame']) != i:
            raise ValueError(f'frame order mismatch for {scene} at {i}')
        for key in controls:
            a, b = before[key], after[key]
            if a != b and (not a or not b or not math.isclose(float(a), float(b), abs_tol=1.e-6)):
                raise ValueError(f'different {key} controls for {scene} at {i}')
        yield margins(before), margins(after)


def panel(draw, series, x, y, width, height):
    values = [v for line in series for v in line if v is not None]
    top, bottom = max([0.] + values), min([0.] + values)
    span = max(top - bottom, 1.e-4)
    top, bottom = top + .08*span, bottom - .08*span

    def pt(i, value):
        return (x + width*i/(len(series[0])-1), y + height*(top-value)/(top-bottom))

    draw.rectangle((x, y, x+width, y+height), fill='#14212e')
    for v in (top, 0, bottom):
        a, b = pt(0, v), pt(len(series[0])-1, v)
        draw.line([a, b], fill='#708a9c' if v == 0 else '#283d4d', width=2)
        if v == 0 or min(abs(v)/(top-bottom), 1) > .13:
            label(draw, x-10, a[1], f'{v:+.2f}' if v else '0', 17, DIM, 'rm')
    for line, color in zip(series, (OLD, NEW)):
        last = None
        for i, v in enumerate(line):
            if v is None:
                last = None
                continue
            point = pt(i, v)
            if last is not None:
                draw.line([last, point], fill=color, width=3)
            if len(line) < 50 or last is None:
                a, b = point
                draw.ellipse((a-3, b-3, a+3, b+3), fill=color)
            last = point
    for i in (0, (len(line)-1)//2, len(line)-1):
        label(draw, pt(i, 0)[0], y+height+21, f'F{i:03}', 16, DIM, 'mm')
    a, b = (sum(v >= 0 for v in line if v is not None) for line in series)
    count = sum(v is not None for v in series[1])
    label(draw, x+width, y-28, f'{a} → {b} / {count}', 20, TEXT, 'rm')


def render(previous, current):
    image = Image.new('RGB', (1960, 1310), BG)
    draw = ImageDraw.Draw(image)
    label(draw, 48, 56, '逐帧对比    /    与独立静帧的差距', 38)
    label(draw, 48, 115, '全图和裁切取视频减静帧，运动区和时间误差取静帧减视频。达到零线即通过，空缺处无可比像素。', 22, DIM)
    for col, (name, color) in enumerate([('上轮', OLD), ('本轮', NEW)]):
        x = 1580 + col*170
        draw.line((x, 60, x+56, 60), fill=color, width=5)
        label(draw, x+70, 58, name, 25, color)
    with (current / 'margins.csv').open('w', newline='') as file:
        out = csv.writer(file)
        out.writerow(['scene', 'frame'] + [f'{s}_{k}' for s in ('previous', 'current') for k in COLUMNS])
        for i, (scene, name) in enumerate(SCENES.items()):
            rows = list(paired(previous, current, scene))
            for j, (a, b) in enumerate(rows):
                out.writerow([scene, j, *a, *b])
            y = 218 + i*274
            label(draw, 44, y+87, name, 24)
            for column, heading in enumerate(HEADINGS):
                x = 258 + 430*column
                label(draw, x, y-28, heading, 20, DIM)
                panel(draw, [[p[stage][column] for p in rows] for stage in range(2)], x, y, 342, 183)
    image.save(current / 'change.png')


if __name__ == '__main__':
    render(*map(Path, sys.argv[1:]))
