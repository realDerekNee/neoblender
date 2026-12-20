"""Time real 1080p Cycles movies on the Mac, releasing the GPU between chunks.

The quality-matched sample counts were selected separately, on one frame per
scene. This measures all frames at those counts. No still-time extrapolation.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

from bounded import lease, renderers
from film_display import GRADE

# spp, inclusive frame count, fps, calibration frame
PROFILES = {'phone': (96, 181, 30, 90), 'fast': (7, 25, 24, 12), 'detail': (88, 25, 24, 12)}
BLENDER_SCRIPT = Path(__file__).resolve().with_name('cycles.py')


def sample_label(spp, threshold):
    if type(spp) is not int or spp <= 0:
        raise ValueError('expected a positive integer sample count')
    if threshold is None:
        return str(spp)
    if not 0 < threshold <= 1:
        raise ValueError('invalid Cycles adaptive threshold')
    return f'{spp}@{threshold}'


def display_grade(name):
    if os.getenv('NB_CYCLES_STUDIO_DISPLAY'):
        if name != 'phone':
            raise ValueError('the Studio lineup transform is only for the phone scene')
        return GRADE
    return None


def config_matches(row, threshold, grade):
    return (row.get('studio_grade') == grade and row.get('threshold') == threshold and row.get('seed', 0) == 0 and
            row.get('min_samples') == (4 if threshold is not None else None))


def load_records(path, name, samples=None, threshold=None, *, grade=None):
    spp, count, _, _ = PROFILES[name]
    if samples is not None:
        spp = samples
    sample_label(spp, threshold)
    rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    if len(rows) > count or any(
        not config_matches(row, threshold, grade) or row['frame'] != i or row['spp'] != spp or not row['device'] or
        not row['oidn'] or not row['seconds'] > 0 for i, row in enumerate(rows)
    ):
        raise ValueError(f'invalid or non-contiguous frames in {path}')
    return rows


def render_chunk(batch, name, blend, start, output, temp, chunk_frames=80, isolated=False, samples=None, threshold=None):
    spp, count, fps, mid = PROFILES[name]
    if samples is not None:
        spp = samples
    grade = display_grade(name)
    level = sample_label(spp, threshold)
    if not 1 <= chunk_frames <= 80:
        raise ValueError('invalid chunk size')
    frames = range(start, min(count, start + chunk_frames))
    logfile = output / f'{name}-{start:03}.log'
    before = renderers() if isolated else set()
    with logfile.open('w') as log:
        code, overlap = batch.run(
            ['blender', '-b', blend, '--python-exit-code', '1', '-P', BLENDER_SCRIPT,
             '--', temp, ','.join(map(str, frames)), level],
            name + str(start), stdout=log, stderr=subprocess.STDOUT)
    if isolated:
        overlap.update(before | renderers())
    rows = [json.loads(line.partition('CYCLESJSON ')[2])
            for line in logfile.read_text(errors='replace').splitlines()
            if 'CYCLESJSON ' in line]
    if code or not rows or len(rows) > len(frames) or any(
        not config_matches(r, threshold, grade) or r['frame'] != frames[i] or r['spp'] != spp or not r['device'] or
        not r['oidn'] or not r['seconds'] > 0 for i, r in enumerate(rows)
    ):
        raise RuntimeError(f'check {logfile}')
    images = temp / level
    if start <= mid < start + len(rows):
        shutil.copyfile(images / f'{mid:03}.png', output / f'{name}-mid.png')
    part = f'{name}-{start:03}-{start + len(rows) - 1:03}.mp4'
    # The encoder may finish before the first subprocess monitor tick.
    before = renderers() if isolated else set()
    begin = time.monotonic()
    code, encoding_overlap = batch.run(
        ['ffmpeg', '-v', 'error', '-nostdin', '-y', '-framerate', str(fps),
         '-start_number', str(start), '-i', images / '%03d.png', '-frames:v', str(len(rows)),
         '-c:v', 'libx264rgb', '-pix_fmt', 'rgb24', '-preset', 'ultrafast', '-crf', '0',
         '-movflags', '+faststart', output / part], part)
    elapsed = time.monotonic() - begin
    if isolated:
        encoding_overlap.update(before | renderers())
    if code:
        raise RuntimeError(f'encoder failed for {part}')
    for i, row in enumerate(rows):
        row.pop('path')
        row.update(part=part, render_overlap=sorted(overlap), encode_seconds=elapsed if i == 0 else 0.,
                   encode_overlap=sorted(encoding_overlap))
    return rows


def has_overlap(rows):
    return any(r['render_overlap'] or r['encode_overlap'] for r in rows)


def movie(name, blend, output, isolated=False, samples=None, threshold=None):
    _, count, _, _ = PROFILES[name]
    output.mkdir(parents=True, exist_ok=True)
    target = Path('target')
    target.mkdir(exist_ok=True)
    record = output / (name + '.jsonl')
    rows = load_records(record, name, samples, threshold, grade=display_grade(name))
    if isolated and has_overlap(rows):
        raise ValueError('use a clean output directory for isolated timings')
    master = output / f'{name}-rgb.mp4'
    if master.exists() and len(rows) != count:
        raise ValueError('master exists without its frame records')
    while not master.exists():
        with lease(output / 'lock.txt', 'cycles-' + name) as batch:
            # Checkpoint small groups on a shared machine. An overlapping
            # group never contributes to the timing or the joined movie.
            while len(rows) < count and batch.left() > 42:
                if isolated and renderers():
                    batch.log('other renderer present, release before timing')
                    break
                with tempfile.TemporaryDirectory(prefix='.cycles-', dir=target) as temp:
                    chunk = render_chunk(batch, name, blend, len(rows), output, Path(temp),
                                         10 if isolated else 80, isolated, samples, threshold)
                if isolated and has_overlap(chunk):
                    batch.log('discard overlapping chunk', chunk[0]['part'])
                    # Retry the same range only if the other renderer has
                    # already finished. Otherwise give up the ticket above.
                    continue
                rows.extend(chunk)
                pending = record.with_suffix('.tmp')
                pending.write_text(''.join(json.dumps(r) + '\n' for r in rows))
                pending.replace(record)
                if not isolated:
                    break
            if len(rows) == count and batch.left() > 5:
                parts = list(dict.fromkeys(r['part'] for r in rows))
                listing = output / f'{name}-parts.txt'
                listing.write_text(''.join(f"file '{file}'\n" for file in parts))
                pending = output / f'{name}-pending.mp4'
                code, _ = batch.run(
                    ['ffmpeg', '-nostdin', '-v', 'error', '-y', '-f', 'concat', '-safe', '1',
                     '-i', listing, '-c', 'copy', '-movflags', '+faststart', pending], name + ' concat')
                if code:
                    raise RuntimeError('concatenation failed')
                pending.replace(master)
        if not master.exists():
            time.sleep(1)
    render = sum(row['seconds'] for row in rows)
    encode = sum(row['encode_seconds'] for row in rows)
    print(name, len(rows), 'render', render, 'encode', encode, 'sum', render + encode,
          'other processes', sorted({tuple(p) for row in rows
                                     for p in row['render_overlap'] + row['encode_overlap']}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scene', choices=PROFILES)
    parser.add_argument('blend', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--isolated', action='store_true',
                        help='discard overlapping groups and yield the GPU while another renderer is present')
    parser.add_argument('--samples', type=int, help='override the historical calibration level')
    parser.add_argument('--threshold', type=float, help='Cycles adaptive stopping threshold, minimum four samples')
    args = parser.parse_args()
    movie(args.scene, args.blend.resolve(strict=True), args.output, args.isolated, args.samples, args.threshold)
