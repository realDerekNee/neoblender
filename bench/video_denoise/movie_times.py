"""Compare full Cycles movies with three NeoBlender renders at fixed calibration levels."""
import argparse
import csv
from fractions import Fraction
import json
import math
from pathlib import Path
from statistics import median
import subprocess

from cycles_movie import PROFILES, load_records


def stream(path, count, fps):
    result = subprocess.check_output([
        'ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
        'stream=width,height,nb_frames,pix_fmt,codec_name,avg_frame_rate', '-of', 'json', path])
    info, = json.loads(result)['streams']
    if (info['width'], info['height'], int(info['nb_frames']), info['pix_fmt'], info['codec_name'],
            Fraction(info['avg_frame_rate'])) != (1920, 1080, count, 'gbrp', 'h264', fps):
        raise ValueError(f'unexpected stream for {path}: {info}')


def check_chunks(name, rows, require_isolation=False):
    if not rows:
        raise ValueError('empty Cycles timing')
    begin = 0
    hardware = rows[0]['device'], rows[0]['blender']
    for i, row in enumerate(rows):
        if (row['device'], row['blender']) != hardware:
            raise ValueError('mixed Blender versions or devices')
        seconds, encode = row['seconds'], row['encode_seconds']
        if (not math.isfinite(seconds) or seconds <= 0 or not math.isfinite(encode)
                or encode < 0 or (encode > 0) != (i == begin)):
            raise ValueError('invalid time or duplicate encode charge')
        if require_isolation and (row['render_overlap'] or row['encode_overlap']):
            raise ValueError(f'other renderer active during {name} part {row["part"]}')
        if i == len(rows) - 1 or row['part'] != rows[i+1]['part']:
            if row['part'] != f'{name}-{begin:03}-{i:03}.mp4':
                raise ValueError('chunk name and frame range differ')
            begin = i + 1


def chosen_median(runs):
    if sorted(row['run'] for row in runs) != ['1', '2', '3']:
        raise ValueError('expected three distinct timing trials')
    seconds = [float(row['seconds']) for row in runs]
    if any(not math.isfinite(t) or t <= 0 for t in seconds):
        raise ValueError('invalid timing trial')
    chosen = [t for t, row in zip(seconds, runs) if row['chosen_median'] == 'True']
    if chosen != [median(seconds)]:
        raise ValueError('selected movie must be the median trial')
    return chosen[0]


def compare(out, data, film, name, source, require_isolation=False):
    from quality import measure, read

    spp, count, fps, mid = PROFILES[name]
    rows = load_records(source / (name + '.jsonl'), name)
    if len(rows) != count:
        raise ValueError(f'{name} has {len(rows)} Cycles frames, expected {count}')
    check_chunks(name, rows, require_isolation)
    for directory in (source, out):
        stream(directory / f'{name}-rgb.mp4', count, fps)
    with (out / 'runs.csv').open() as file:
        runs = [r for r in csv.DictReader(file) if r['scene'] == name]
    neo = chosen_median(runs)
    with (out / (name + '.json')).open() as file:
        details = json.load(file)['artifacts'][0]['details']
    if abs(details['ms'] * .001 - neo) > 1e-6 or details['frames'] != count:
        raise ValueError('chosen movie metadata mismatch')
    render = sum(r['seconds'] for r in rows)
    encode = sum(r['encode_seconds'] for r in rows)
    total = render + encode
    ref = film / 'q/nbref_f90.png' if name == 'phone' else data / f'{name}-ref' / f'{mid:03}.png'
    cref = film / 'q/cycref_f90.png' if name == 'phone' else data / f'cy-{name}/r512' / f'{mid:03}.png'
    nb_db, nb_edge, nb_ssim = measure(read(out / f'{name}-after.png'), read(ref))
    cy_db, cy_edge, cy_ssim = measure(read(source / f'{name}-mid.png'), read(cref))
    overlap = sorted({tuple(p) for r in rows for p in r['render_overlap'] + r['encode_overlap']})
    return dict(scene=name, frames=count, fps=fps, calibration_frame=mid, cycles_spp=spp,
                nb_mid_db=nb_db, cycles_mid_db=cy_db, mid_delta_db=round(nb_db-cy_db, 4),
                nb_edge_db=nb_edge, cycles_edge_db=cy_edge, nb_ssim_y=nb_ssim, cycles_ssim_y=cy_ssim,
                nb_seconds=neo, cycles_render_png_seconds=render, cycles_encode_seconds=encode,
                cycles_seconds=total, render_only_ratio=render/neo, full_ratio=total/neo,
                chunks=sum(row['encode_seconds'] > 0 for row in rows), overlap=json.dumps(overlap))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    parser.add_argument('scratch', type=Path)
    parser.add_argument('film', type=Path)
    parser.add_argument('--repeat', nargs='*', choices=PROFILES, default=[])
    parser.add_argument('--require-isolation', action='store_true',
                        help='reject a Cycles segment that overlapped another renderer')
    args = parser.parse_args()
    data = []
    for name in PROFILES:
        source = args.results / 'cycles'
        if name in args.repeat:
            source /= 'repeat'
        row = compare(args.results, args.scratch, args.film, name, source, args.require_isolation)
        row['records'] = str((source / (name + '.jsonl')).relative_to(args.results))
        print(name, 'NeoBlender', row['nb_seconds'], 'Cycles', row['cycles_seconds'],
              'ratio', row['full_ratio'], 'overlap', row['overlap'])
        data.append(row)
    with (args.results / 'movie-times.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
