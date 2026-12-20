"""Tile the measured pixels at 2x by exact repetition, without a display transform."""
import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

d = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent)
with (d / 'proof/windows.csv').open() as f:
    regions = {r['scene']: (int(r['frozen_x']), int(r['frozen_y'])) for r in csv.DictReader(f)}
for name, tags in [('original', ['rawPhone', 'rawStage', 'rawPerfume']),
                   ('adaptive', ['activePhone', 'activeStageB', 'activePerfume'])]:
    out = d / (name + '-200.png')
    cmd = ['ffmpeg', '-v', 'error', '-y', '-filter_complex_threads', '1']
    graph, windows = [], []
    for r, tag in enumerate(tags):
        x, y = regions[['phone', 'stage', 'perfume'][r]]
        for c, branch in enumerate(['ref0', 'base', 'edge', 'shaft']):
            src = d / 'images' / tag / (branch + '.png')
            cmd.extend(['-threads', '1', '-i', str(src)])
            i = r*4+c
            graph.append(f'[{i}:v]format=rgb24,crop=208:144:{x}:{y},scale=416:288:flags=neighbor,format=rgb24[t{i}]')
            windows.append((r, c, x, y, src))
        graph.append(''.join(f'[t{i}]' for i in range(4*r, 4*r+4))+f'hstack=inputs=4[r{r}]')
    graph.append('[r0][r1][r2]vstack=inputs=3[plate]')
    subprocess.run(cmd + ['-filter_complex', ';'.join(graph), '-map', '[plate]', '-frames:v', '1',
                          '-threads', '1', '-pix_fmt', 'rgb24', str(out)], check=True)
    with Image.open(out) as image:
        panel = np.asarray(image)
    for r, c, x, y, src in windows:
        with Image.open(src) as image:
            original = np.asarray(image.convert('RGB'))[y:y+144, x:x+208]
        tile = panel[r*288:(r+1)*288, c*416:(c+1)*416]
        for a in range(2):
            for b in range(2):
                assert np.array_equal(tile[a::2, b::2], original)
    print(out.name, '12/12 pixel-exact tiles')
