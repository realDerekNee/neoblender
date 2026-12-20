"""Compare full Cycles movies with three NeoBlender renders at fixed calibration levels."""
import argparse
import csv
from fractions import Fraction
import json
from pathlib import Path
from statistics import median
import subprocess

from cycles_movie import PROFILES, load_records
from quality import measure, read


def stream(path, count, fps):
    result = subprocess.check_output([
        'ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
        'stream=width,height,nb_frames,pix_fmt,codec_name,avg_frame_rate', '-of', 'json', path])
    info, = json.loads(result)['streams']
    if (info['width'], info['height'], int(info['nb_frames']), info['pix_fmt'], info['codec_name'],
            Fraction(info['avg_frame_rate'])) != (1920, 1080, count, 'gbrp', 'h264', fps):
        raise ValueError(f'unexpected stream for {path}: {info}')


def compare(out, data, film, name, source):
    spp, count, fps, mid = PROFILES[name]
    rows = load_records(source / (name + '.jsonl'), name)
    if len(rows) != count:
        raise ValueError(f'{name} has {len(rows)} Cycles frames, expected {count}')
    charged = set()
    for row in rows:
        if row['encode_seconds'] < 0 or (row['encode_seconds'] > 0) != (row['part'] not in charged):
            raise ValueError('every part must be charged once')
        charged.add(row['part'])
    for directory in (source, out):
        stream(directory / f'{name}-rgb.mp4', count, fps)
    with (out / 'runs.csv').open() as file:
        runs = [r for r in csv.DictReader(file) if r['scene'] == name]
    neo = median(float(row['seconds']) for row in runs)
    chosen = [float(row['seconds']) for row in runs if row['chosen_median'] == 'True']
    if len(runs) != 3 or chosen != [neo]:
        raise ValueError(f'inconsistent timing sample for {name}')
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
                chunks=len(charged), overlap=json.dumps(overlap))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    parser.add_argument('scratch', type=Path)
    parser.add_argument('film', type=Path)
    parser.add_argument('--repeat', nargs='*', choices=PROFILES, default=[])
    args = parser.parse_args()
    data = []
    for name in PROFILES:
        source = args.results / 'cycles'
        if name in args.repeat:
            source /= 'repeat'
        row = compare(args.results, args.scratch, args.film, name, source)
        row['records'] = str((source / (name + '.jsonl')).relative_to(args.results))
        print(name, 'NeoBlender', row['nb_seconds'], 'Cycles', row['cycles_seconds'],
              'ratio', row['full_ratio'], 'overlap', row['overlap'])
        data.append(row)
    with (args.results / 'movie-times.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
