"""Locate the residual error relative to the same still and high-spp reference.

Run with locked.py and pass the old run, the new run and the reference directory.
The maps are diagnostics. All acceptance metrics use original decoded pixels.
"""
import csv
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image, ImageColor, ImageDraw

from compare import BG, DIM, OLD, NEW, label


def decode(path, indices):
    # Select by decoded ordinal, including the original first and last frames.
    expression = '+'.join(f'eq(n\\,{i})' for i in indices)
    raw = subprocess.check_output([
        'ffmpeg', '-nostdin', '-xerror', '-v', 'error', '-threads', '2', '-i', path,
        '-vf', 'select='+expression, '-fps_mode', 'passthrough', '-pix_fmt', 'rgb24',
        '-f', 'rawvideo', '-',
    ])
    return np.frombuffer(raw, dtype=np.uint8).reshape(len(indices), 1080, 1920, 3)


def rgb(path):
    with Image.open(path) as pic:
        return np.asarray(pic.convert('RGB'))


def score(pic, ref):
    diff = np.subtract(pic, ref, dtype=np.float32)
    return np.square(diff).mean(axis=2)


def map_pixels(error, block, limit):
    h, w = error.shape
    dy, dx = block
    tiles = error.reshape(h//dy, dy, w//dx, dx).mean(axis=(1, 3))
    ink = np.where((tiles > 0)[..., None], ImageColor.getrgb(OLD), ImageColor.getrgb(NEW))
    neutral = np.array([35, 47, 60])
    strength = np.minimum(1, abs(tiles)/limit)[..., None]
    return Image.fromarray((neutral*(1-strength) + ink*strength).astype('uint8'))


def make_sheet(scene, before, after, data):
    phone = scene == 'phone'
    indices = list(range(105, 110)) if phone else [0, 12, 13, 24]
    movies = [decode(d/(scene+'-rgb.mp4'), indices) for d in (before, after)]
    sheet = Image.new('RGB', (1720, 1036 if phone else 1256), BG)
    draw = ImageDraw.Draw(sheet)
    title = '白机身扫光   /   512 spp 参考' if phone else '快速运动与倒影   /   256 spp 参考'
    label(draw, 36, 50, title, 32)
    label(draw, 1140, 50, '■  视频误差较大', 23, OLD)
    label(draw, 1424, 50, '■  静帧误差较大', 23, NEW)
    block, limit = ((5, 2), 40) if phone else ((8, 8), 8)
    label(draw, 36, 105, f'色块为视频减静帧的 RGB 均方误差，每块 {block[1]}×{block[0]} 像素。'
          f'色阶在 ±{limit} 灰阶² 饱和。数字为视频相对静帧的 PSNR 差。', 22, DIM)
    if not phone:
        for j, name in enumerate(['本轮成片', '64 spp 静帧', '上轮误差', '本轮误差']):
            label(draw, 36+416*j, 163, name, 23)
    region = np.s_[310:1040, 1030:1100] if phone else np.s_[:, :]
    records = []
    for k, frame in enumerate(indices):
        folder = ('phone-ref' if frame == 105 else 'gt-512-phone') if phone else 'gt-256-fast'
        ref = rgb(data / folder / f'{frame:03}.png')[region]
        still = rgb(data / ('anchors' if phone else 'fast-still') / f'{frame:03}.png')[region]
        control = score(still, ref)
        video = [m[k][region] for m in movies]
        loss = [score(pic, ref) for pic in video]
        gaps = [10*np.log10(control.mean(dtype='d')/a.mean(dtype='d')) for a in loss]
        maps = [map_pixels(a-control, block, limit) for a in loss]
        records.append((scene, frame, *gaps, *[(a-control).mean(dtype='d') for a in loss]))
        imgs = [Image.fromarray(video[1]), Image.fromarray(still), *maps]
        if phone:
            x, y, step, size = 36+334*k, 212, 78, (70, 730)
            label(draw, x, 155, f'F{frame:03}', 24)
            for j, name in enumerate(['本轮', '静帧', '上轮差', '本轮差']):
                label(draw, x+step*j, 189, name, 18, DIM)
        else:
            x, y, step, size = 36, 188+265*k, 416, (400, 225)
            label(draw, x, y+245, f'F{frame:03}', 22)
        for j, pic in enumerate(imgs):
            method = Image.Resampling.NEAREST if j >= 2 else Image.Resampling.LANCZOS
            sheet.paste(pic.resize(size, method), (x+step*j, y))
        label(draw, x if phone else x+step*2, y+size[1]+(36 if phone else 20),
              f'{gaps[0]:+.3f}  →  {gaps[1]:+.3f} dB', 22)
    sheet.save(after/f'{scene}-loss.png')
    return records


if __name__ == '__main__':
    before, after, data = map(Path, sys.argv[1:])
    with (after/'loss.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['scene', 'frame', 'before_db_gap', 'after_db_gap', 'before_mse_excess', 'after_mse_excess'])
        for clip in ('phone', 'fast'):
            writer.writerows(make_sheet(clip, before, after, data))
