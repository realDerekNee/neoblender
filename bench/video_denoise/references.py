"""Bind both video runs to one complete set of independent still controls.

CSV rows describe frames, including individual slices of the two P8 buffers.
The revision is supplied by the build that rendered the controls. Check the
manifest against the reference tree again before evaluating another candidate.
"""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
import re

from PIL import Image


def layout(scene, spp, frame):
    if scene == 'p8':
        return 'p8/' + ('still' if spp == 64 else 'reference') + '.rgba'
    if spp == 64:
        folder = 'anchors' if scene == 'phone' else scene + '-still'
    elif spp == 512 and (scene != 'phone' or frame in (90, 105)):
        folder = scene + '-ref'
    else:
        folder = f'gt-{spp}-{scene}'
    return f'{folder}/{frame:03d}.png'


def required():
    for scene, count in (('phone', 181), ('fast', 25), ('detail', 25), ('p8', 17)):
        for i in range(count):
            for n in (64, 256):
                yield scene, n, i
        if scene != 'p8':
            yield scene, 512, count // 2
    for i in range(105, 110):
        yield 'phone', 512, i


def index(records, revision):
    if not re.fullmatch(r'[0-9a-f]{40}', revision):
        raise ValueError('expected the full reference build revision')
    result = {}
    for row in records:
        scene = row['scene']
        n, i = int(row["spp"]), int(row["frame"])
        key = scene, n, i
        if key in result:
            raise ValueError(f'duplicate control {key}')
        seed = 42 if n == 64 else 79103 if scene == 'p8' else 587
        denoiser = ('none' if n != 64 else
                    'oidn-quality-metal' if scene == 'phone' else 'metal-nn')
        if (row['revision'] != revision or int(row['seed']) != seed or
                row['denoiser'] != denoiser or row['path'] != layout(*key) or
                not re.fullmatch(r'[0-9a-f]{64}', row['sha256'])):
            raise ValueError(f'wrong reference metadata for {key}')
        result[key] = row
    missing = set(required()).symmetric_difference(result)
    if missing:
        raise ValueError(f'mismatched reference coverage, first gap {min(missing)}')
    return result


def digest(root, key):
    scene, _, i = key
    path = root / layout(*key)
    if scene == 'p8':
        size = 192 * 128 * 4
        if path.stat().st_size != 17 * size:
            raise ValueError(f'incomplete P8 buffer {path}')
        with path.open('rb') as f:
            f.seek(i * size)
            return sha256(f.read(size)).hexdigest()
    with Image.open(path) as image:
        if image.format != 'PNG' or image.size != (1920, 1080) or image.mode not in ('RGB', 'RGBA'):
            raise ValueError(f'unexpected control format {path}')
        image.verify()
    return sha256(path.read_bytes()).hexdigest()


def check(root, manifest, revision):
    with manifest.open(newline='') as src:
        controls = index(csv.DictReader(src), revision)
    for key, row in controls.items():
        if digest(root, key) != row['sha256']:
            raise ValueError(f'changed control {key}')
    return len(controls)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('revision')
    print(check(**vars(parser.parse_args())), 'independent controls verified')
