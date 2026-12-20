"""Audit the F117 shoulder on decoded 1080p RGB, without fitting to the reference.

The fixed window and suspect column are from the *previous* movie. A dark
line adds positive second difference along x. Averaging down the column
suppresses isolated Monte Carlo noise. Also search for residual lines nearby
so merely shifting a defect by a pixel does not earn a clean result.
"""
import argparse
import csv
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw

from compare import BG, DIM, H, NEW, OLD, TEXT, W, label

BOX = (1000, 340, 1120, 760)
FRAMES = (116, 117, 118)
SHAPE = (420, 120, 3)


def read(path, crop=False):
    with Image.open(path) as im:
        if crop:
            if im.size != (W, H):
                raise ValueError(f'{path} is not full-frame')
            im = im.crop(BOX)
        return checked(np.asarray(im.convert('RGB')))


def checked(image):
    if image.shape != SHAPE or image.dtype != np.uint8:
        raise ValueError('expected a native RGB8 camera window')
    return image


def control(window, full_crop):
    delta = np.abs(checked(window).astype('i') - checked(full_crop))
    if delta.max() > 1 or np.count_nonzero(delta) > 0.001 * delta.size:
        raise ValueError('different camera window, sampling or display transfer')
    return int(np.count_nonzero(delta))


def frames(movie, wanted):
    cmd = ['ffmpeg', '-nostdin', '-v', 'error', '-xerror', '-threads', '2', '-i', movie,
           '-vf', 'crop=120:420:1000:340', '-fps_mode', 'passthrough', '-pix_fmt', 'rgb24',
           '-f', 'rawvideo', '-']
    size = int(np.prod(SHAPE))
    output = {}
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        for i in range(181):
            block = proc.stdout.read(size)
            if len(block) != size:
                raise ValueError(f'short phone movie at F{i}')
            if i in wanted:
                output[i] = np.frombuffer(block, np.uint8).reshape(SHAPE)
        if proc.stdout.read(1) or proc.wait():
            raise ValueError('invalid frame count or decoding error')
    return output


def signal(rgb):
    # Film rows 550 through 579. An affine illumination ramp has zero dip.
    line = checked(rgb)[210:240].mean(axis=(0, 2))
    dip = 0.5 * (line[:-2] + line[2:]) - line[1:-1]
    return line[63], dip[62], dip[54:71]


def measure(rgb, reference):
    column, dip, nearby = signal(rgb)
    actual, expected, region = signal(reference)
    residual = rgb[:, 30:100].astype(float) - reference[:, 30:100]
    mse = np.mean(residual**2)
    return dict(band_db=10*np.log10(255**2/mse) if mse else float('inf'),
                mean_error=residual.mean(), column=column, reference_column=actual,
                local_dip=dip, reference_dip=expected, dip_error=abs(dip - expected),
                largest_nearby_error=np.max(np.abs(nearby - region)))


def audit(before, current, data, truth, dest):
    mismatches = control(read(truth/'roi117_256.png'), read(data/'gt-256-phone/117.png', True))
    extra = sorted(int(p.stem[3:6]) for p in truth.glob('roi???_4096.png'))
    wanted = sorted(set(extra).union(FRAMES))
    baseline, movie = [frames(d/'phone-rgb.mp4', wanted) for d in (before, current)]
    board = Image.new('RGB', (1810, 1172), BG)
    draw = ImageDraw.Draw(board)
    label(draw, 42, 52, '白色机身   /   镜头肩部暗痕', 36)
    label(draw, 42, 110, '原生像素放大 3 倍。红线标出 F117 测量行，四列使用相同的画面坐标。', 23, DIM)
    titles = [('previous', '上轮视频', OLD), ('current', '本轮视频', NEW),
              ('still', '独立 64 spp 静帧', TEXT), ('raw', '独立无降噪参考', TEXT)]
    for k, (_, caption, color) in enumerate(titles):
        label(draw, 154+415*k, 176, caption, 25, color)
    rows = []
    for i in wanted:
        n = 8192 if i == 117 else 4096
        ref = read(truth/f'roi{i}_{n}.png')
        still = read(data/f'anchors/{i:03}.png', True)
        for k, ((source, _, _), rgb) in enumerate(zip(titles, (baseline[i], movie[i], still, ref))):
            result = measure(rgb, ref)
            if source != 'raw':
                rows.append(dict(frame=i, stage=source, reference_spp=n, **result))
            if i not in FRAMES:
                continue
            x, y = 154+415*k, 219+FRAMES.index(i)*292
            patch = Image.fromarray(rgb[188:266])
            board.paste(patch.resize((360, 234), Image.Resampling.NEAREST), (x, y))
            if k == 0:
                label(draw, 37, y+117, f'F{i}', 26)
            if i == 117:
                draw.line((x-9, y+66, x-9, y+155), fill='#ff7777', width=4)
            text = f"{result['band_db']:.3f} dB" if k != 3 else f'{n:,} spp'
            label(draw, x, y+257, text, 23, DIM)
    label(draw, 42, 1133, f'分数按 70 × 420 像素带计算。原位窗口与全图同种子对照有 {mismatches} 个通道相差 1 灰阶。', 22, DIM)
    dest.mkdir(exist_ok=True, parents=True)
    board.save(dest/'shoulder.png')
    with (dest/'shoulder.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ('before', 'current', 'data', 'truth', 'dest'):
        cli.add_argument(field, type=Path)
    audit(**vars(cli.parse_args()))
