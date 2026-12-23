"""Diagnose the three thin reflections in film22 F136..148, on decoded RGB.

Usage: python3 glints.py old.mp4 new.mp4 still128.png out_dir
Coordinates are fixed from raw path moments, before inspecting either codec.
"""
import argparse
import csv
from pathlib import Path
import subprocess as sp

import numpy as np
from PIL import Image

# Center columns of the three reflections. They move across the lenses.
COLUMNS = [
    (1313, 1468, 1313), (1315, 1470, 1315), (1318, 1472, 1317),
    (1320, 1474, 1320), (1322, 1477, 1322), (1324, 1479, 1324),
    (1327, 1481, 1326), (1329, 1483, 1329), (1331, 1486, 1331),
    (1333, 1488, 1333), (1335, 1490, 1335), (1338, 1493, 1337),
    (1340, 1495, 1339),
]


def stripe(rgb, x, y):
    # Luminance in code values. Subtract only the longitudinal trend, without
    # blurring neighboring columns. A uniform line has zero residual.
    patch = rgb[y-30:y+31, x-2:x+3] @ np.array([.2126, .7152, .0722])
    kernel = np.exp(-.5 * (np.arange(-10, 11) / 2.4)**2)
    kernel /= kernel.sum()
    padded = np.pad(patch, ((10, 10), (0, 0)), mode='symmetric')
    low = np.lib.stride_tricks.sliding_window_view(padded, len(kernel), axis=0) @ kernel
    residual = patch - low
    return dict(mean=patch.mean(), rms=np.mean(residual**2)**.5,
                peak=residual.max(), pixels_above_24=int((residual > 24).sum()))


def measure(source, index, rgb):
    if rgb.shape != (1080, 1920, 3):
        raise ValueError(f'unexpected image shape {rgb.shape}')
    for lens, (x, y) in enumerate(zip(COLUMNS[index], (237, 324, 409)), 1):
        yield dict(source=source, frame=136+index, lens=lens, x=x, y=y, **stripe(rgb, x, y))


def decode(movie):
    cmd = ['ffmpeg', '-nostdin', '-v', 'error', '-threads', '2', '-i', movie,
           '-pix_fmt', 'rgb24', '-threads', '1', '-f', 'rawvideo', '-']
    with sp.Popen(cmd, stdout=sp.PIPE) as proc:
        for index in range(len(COLUMNS)):
            buf = proc.stdout.read(1920*1080*3)
            if len(buf) != 1920*1080*3:
                raise ValueError(f'incomplete movie {movie} at frame {index}')
            yield np.frombuffer(buf, np.uint8).reshape(1080, 1920, 3)
        if proc.stdout.read(1):
            proc.kill()
            raise ValueError(f'expected 13 frames in {movie}')
        if proc.wait():
            raise ValueError(f'decoder failed for {movie}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('before', 'after', 'still', 'out'):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for source, movie in [('before', args.before), ('after', args.after)]:
        for index, rgb in enumerate(decode(movie)):
            rows.extend(measure(source, index, rgb))
            if index == 8:
                Image.fromarray(rgb).save(args.out / f'{source}-F144.png')
    rows.extend(measure('still128', 8, np.asarray(Image.open(args.still).convert('RGB'))))
    with (args.out/'glints.csv').open('w') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for source in ('before', 'after', 'still128'):
        for single in ([True] if source == 'still128' else [True, False]):
            sample = [r for r in rows if r['source'] == source and (not single or r['frame'] == 144)]
            print(source, 'F144' if single else 'F136-148',
                  'mean %.2f' % np.mean([r['mean'] for r in sample]),
                  'RMS %.2f' % np.mean([r['rms'] for r in sample]),
                  'bright pixels', sum(r['pixels_above_24'] for r in sample))


if __name__ == '__main__':
    main()
