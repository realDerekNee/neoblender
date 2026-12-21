"""Audit the archived display chain without changing rendered outputs or scores.

Pass the path to the R2 working data. This check needs
the display-only readbacks from audit_agx.py. Inputs under high/ are R1 archives.
"""
from pathlib import Path
import csv
import hashlib
import sys

import numpy as np
from PIL import Image

report = Path(__file__).resolve().parent
data = Path(sys.argv[1]).resolve()
old = data.parent / '.lag'
seeds = (365, 2027, 7919)
marks = {'all': (495, 525, 785, 720), 'center': (550, 570, 710, 720),
         'corner': (710, 525, 745, 570), 'band': (710, 570, 745, 720)}


def read(path):
    return np.asarray(Image.open(path).convert('RGB'), dtype=float)


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def product_look(rgb):
    """Independent numerical check of shot.rs PRODUCT_LOOK and look.rs."""
    y, x = np.mgrid[525:720, 495:785].astype(np.float32)
    r2 = ((x - 639.5) ** 2 + (y - 359.5) ** 2) / ((1280**2 + 720**2) / 4)
    gain = (1 + ((1 - 0.55 * 0.1) ** -0.5 - 1) * r2) ** -2
    q = rgb.astype(np.float32) / 255.
    v = np.where(q <= 0.04045, q/12.92, ((q+0.055)/1.055)**2.4) * gain[:, :, None]
    out = np.where(v <= 0.0031308, v*12.92, 1.055*v**(1/2.4)-0.055)
    return np.floor(out.clip(0, 1)*255 + .5).astype(float)


def region(img):
    return img[525:720, 495:785]


panel = read(report/'r17-reflection.png')
reference = panel[33:423:2, 8:588:2]
cycles = panel[33:423:2, 598:1178:2]
assert np.array_equal(reference, region(read(old/'perfume_glass.png')))
with (report/'r17-regions.csv').open() as stream:
    records = {row['name']: row for row in csv.DictReader(stream) if row['region']=='reflection'}
display = data/'archived/p/display'
assert np.array_equal(reference, read(display/'ref.png')), 'reference view mismatch'

rows = []
for label in ['cycles', *(f'{arm}-{seed}' for arm in ('base', 'fine') for seed in seeds)]:
    if label == 'cycles':
        actual = view = cycles
        source = report/'r17-reflection.png'
        replay = product_look(cycles)
        record = records['Cycles (512)']
    else:
        folder = old/'high/p'/label
        source, = folder.glob('*.png')
        actual = region(read(source))
        view = read(display/(label+'.png'))
        replay = product_look(view)
        record = records['Neo '+label.split('-')[1]] if label.startswith('base') else None
        if record is not None:
            assert hash_file(source) == record['input_sha']
    if record is not None:
        assert np.isclose(abs(actual-reference).mean(), float(record['display_mae']))

    for name, (a, b, c, d) in marks.items():
        sl = np.s_[b-525:d-525, a-495:c-495]
        target = product_look(reference)
        with_look = replay if label == 'cycles' else actual
        check = (actual-replay)[sl]
        row = dict(image=label, part=name,
                   actual_mae=abs((actual-reference)[sl]).mean(),
                   actual_delta=(actual-reference)[sl].mean(),
                   both_with_look_mae=abs((with_look-target)[sl]).mean(),
                   both_with_look_delta=(with_look-target)[sl].mean(),
                   view_to_actual=abs((actual-view)[sl]).mean() if label != 'cycles' else '',
                   replay_mae=abs(check).mean() if label != 'cycles' else '',
                   replay_max=abs(check).max() if label != 'cycles' else '',
                   actual_sha=hash_file(source))
        rows.append(row)

for part in marks:
    for kind in ('cycles', 'base', 'fine'):
        group = [r for r in rows if r['image'].startswith(kind) and r['part'] == part]
        print(part, kind, *(round(np.mean([r[k] for r in group]), 5)
                            for k in ('actual_mae','actual_delta','both_with_look_mae','both_with_look_delta',
                                      'view_to_actual','replay_mae','replay_max') if group[0][k] != ''))
with (report/'view-check.csv').open('w', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
