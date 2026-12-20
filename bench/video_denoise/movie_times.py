"""Compare full Cycles movies with isolated NeoBlender renders at fixed calibration levels."""
import argparse
import csv
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess

from cycles_movie import PROFILES, load_records
from verify import check
from film_display import GRADE


def stream(path, count, fps):
    result = subprocess.check_output([
        'ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
        'stream=width,height,nb_frames,pix_fmt,codec_name,avg_frame_rate', '-of', 'json', path])
    info, = json.loads(result)['streams']
    if (info['width'], info['height'], int(info['nb_frames']), info['pix_fmt'], info['codec_name'],
            Fraction(info['avg_frame_rate'])) != (1920, 1080, count, 'gbrp', 'h264', fps):
        raise ValueError(f'unexpected stream for {path}: {info}')


def check_midpoint(movie, frame, image):
    """Reject a stale review PNG, even when its dimensions and filename match."""
    from PIL import Image

    raw = subprocess.check_output([
        'ffmpeg', '-nostdin', '-v', 'error', '-threads', '2', '-i', movie,
        '-vf', f"select='eq(n,{frame})'", '-frames:v', '1', '-pix_fmt', 'rgb24',
        '-f', 'rawvideo', '-'])
    with Image.open(image) as reference:
        if reference.size != (1920, 1080) or raw != reference.convert('RGB').tobytes():
            raise ValueError(f'{image} does not match frame {frame} of {movie}')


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


def single_trial(runs, log):
    """An explicitly requested single take needs its own clean, bounded timing record."""
    if len(runs) != 1 or runs[0]['run'] != '1' or runs[0]['chosen_median'] != 'False':
        raise ValueError('expected one trial, without a selected median')
    return clean_seconds(runs[0], log)


def clean_seconds(run, log):
    seconds = float(run['seconds'])
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError('invalid timing trial')
    records = [line.split() for line in log.splitlines()]
    matches = [r for r in records if len(r) > 4 and r[3] == run['record'] and r[4] == 'wall']
    if not matches or matches[-1][6:] != ['exit', '0', 'overlap', '[]']:
        raise ValueError('missing or non-isolated timing record')
    wall = float(matches[-1][5])
    if not math.isfinite(wall) or wall + .01 < seconds or wall > 600:
        raise ValueError('inconsistent trial duration')
    return seconds


def isolated_median(runs, log):
    """Verify all three timed samples, including the two discarded by the median."""
    seconds = chosen_median(runs)
    records = {r['record'] for r in runs}
    if len(records) != 3:
        raise ValueError('repeated timing record')
    for row in runs:
        clean_seconds(row, log)

    # A process can join the queue many times. Associate each wall time
    # with its own completed lease. Several short movies may share one.
    leases = {}
    verified = []
    for line in log.splitlines():
        fields = line.split()
        if len(fields) < 5:
            continue
        pid, action = fields[2:4]
        if action == 'locked':
            leases[pid] = (fields[4:], [])
        elif action == 'release' and pid in leases:
            label, timings = leases.pop(pid)
            if not timings:
                continue
            if fields[4:-2] != label or fields[-2] != 'held':
                raise ValueError('mismatched lease')
            held = float(fields[-1])
            wall = sum(duration for _, duration in timings)
            if not math.isfinite(held) or held > 600 or held + .01 < wall:
                raise ValueError('invalid lease duration')
            verified.extend(name for name, _ in timings)
        elif action in records and fields[4] == 'wall':
            if pid not in leases:
                raise ValueError('trial outside lease')
            leases[pid][1].append((action, float(fields[5])))
    if sorted(verified) != sorted(records):
        raise ValueError('missing or ambiguous timed lease')
    return seconds


def traced_spp(details):
    """Count new camera paths on the actual output grid, including low-res guides."""
    counts = [details['temporal_' + stage + '_paths'] for stage in ('observation', 'guide', 'repair')]
    shape = [details[k] for k in ('width', 'height', 'frames')]
    if (any(type(n) is not int or n < 0 for n in counts) or counts[0] == 0 or
            any(type(n) is not int or n <= 0 for n in shape)):
        raise ValueError('missing or invalid path counters')
    return sum(counts) / math.prod(shape)


def same_db(a, b):
    """Require the same displayed hundredth and less than half a unit of rounding error."""
    return (math.isfinite(a) and math.isfinite(b) and abs(a - b) < .005
            and format(a, '.2f') == format(b, '.2f'))


def ratios(quality_passed, overlap, seconds, render, encode, nb_db, cy_db):
    if not quality_passed or overlap or not same_db(nb_db, cy_db):
        return None, None
    return render / seconds, (render + encode) / seconds


def common_reference_ratio(quality, overlap, seconds, render, encode, nb_db, cy_db, *,
                           isolated_triple, reference_root):
    """Price equal midpoint PSNR independently of the original delivery deadline."""
    if not isolated_triple or reference_root is None:
        return None
    return ratios(quality, overlap, seconds, render, encode, nb_db, cy_db)[1]


def reference_grade(ref):
    manifest = ref.with_suffix('.json')
    if not manifest.exists():
        return None
    record = json.loads(manifest.read_text())
    if (record['studio_grade'] != GRADE or record['spp'] != 2048
            or record['reference_sha256'] != hashlib.sha256(ref.read_bytes()).hexdigest()):
        raise ValueError('Studio reference display or digest mismatch')
    return GRADE


def compare(out, data, film, name, source, require_isolation=False, single=False,
            *, samples=None, phone_limit=None, reference_root=None, threshold=None):
    from quality import cycles_reference, read, shared_scores

    spp, count, fps, mid = PROFILES[name]
    if samples is not None:
        spp = samples
    ref = cycles_reference(data, film, name, mid, reference_root)
    grade = reference_grade(ref) if reference_root is not None and name == 'phone' else None
    rows = load_records(source / (name + '.jsonl'), name, spp, threshold, grade=grade)
    if len(rows) != count:
        raise ValueError(f'{name} has {len(rows)} Cycles frames, expected {count}')
    check_chunks(name, rows, require_isolation or single)
    for directory in (source, out):
        stream(directory / f'{name}-rgb.mp4', count, fps)
    check_midpoint(source / f'{name}-rgb.mp4', mid, source / f'{name}-mid.png')
    check_midpoint(out / f'{name}-rgb.mp4', mid, out / f'{name}-after.png')
    with (out / 'runs.csv').open() as file:
        runs = [r for r in csv.DictReader(file) if r['scene'] == name]
    if single:
        neo = single_trial(runs, (out / 'log.txt').read_text())
    elif require_isolation:
        neo = isolated_median(runs, (out / 'log.txt').read_text())
    else:
        neo = chosen_median(runs)
    with (out / (name + '.json')).open() as file:
        details = json.load(file)['artifacts'][0]['details']
    if abs(details['ms'] * .001 - neo) > 1e-6 or details['frames'] != count:
        raise ValueError('chosen movie metadata mismatch')
    render = sum(r['seconds'] for r in rows)
    encode = sum(r['encode_seconds'] for r in rows)
    total = render + encode
    scores = shared_scores(read(out / f'{name}-after.png'), read(source / f'{name}-mid.png'), read(ref))
    nb_db, cy_db = scores.pop('nb_db'), scores.pop('cycles_db')
    overlap = sorted({tuple(p) for r in rows for p in r['render_overlap'] + r['encode_overlap']})
    # Recheck the current frame evidence, including the independent 512 spp
    # sweep, rather than trusting a stale summary or a single calibration image.
    passed = check(name, count, None, out)['passed']
    allowed = passed and (name != 'phone' or (phone_limit is not None and 0 < neo <= phone_limit))
    trace_ratio, ratio = ratios(allowed, overlap, neo, render, encode, nb_db, cy_db)
    matched = common_reference_ratio(passed, overlap, neo, render, encode, nb_db, cy_db,
                                     isolated_triple=require_isolation and not single,
                                     reference_root=reference_root)
    return dict(scene=name, frames=count, fps=fps, calibration_frame=mid, cycles_spp=spp, cycles_threshold=threshold,
                nb_traced_spp=traced_spp(details), quality_passed=passed, db_matched=same_db(nb_db, cy_db),
                nb_mid_db=nb_db, cycles_mid_db=cy_db, mid_delta_db=round(nb_db-cy_db, 4),
                studio_grade=json.dumps(grade), reference_sha256=hashlib.sha256(ref.read_bytes()).hexdigest(),
                reference_spp=2048 if reference_root is not None or name == 'phone' else 512, **scores,
                nb_seconds=neo, cycles_render_png_seconds=render, cycles_encode_seconds=encode,
                cycles_seconds=total, common_reference_ratio=matched, render_only_ratio=trace_ratio, full_ratio=ratio,
                chunks=sum(row['encode_seconds'] > 0 for row in rows), overlap=json.dumps(overlap))


def comparison_sheet(out, data, single=False):
    """Use the fixed sample counts from the actual timed movies, even if a different level is closer."""
    from PIL import Image, ImageDraw
    from compare import BG, DIM, NEW, OLD, TEXT, label

    shots = {'phone': ('多色手机', 704, 342), 'fast': ('红球过栏杆', 638, 514),
             'detail': ('拉丝金属盘', 850, 218)}
    board = Image.new('RGB', (1920, 1332), BG)
    draw = ImageDraw.Draw(board)
    label(draw, 48, 58, '整段渲染耗时    /    Cycles 指定画质档', 40)
    label(draw, 48, 117, '1080p  ·  Metal  ·  含无损编码。下图取自计时成片，按原尺寸裁切。两边用同一张 Cycles 高采样参考，分数包含颜色偏差。', 24, DIM)
    for j, row in enumerate(data):
        scene = row['scene']
        name, x, y = shots[scene]
        top = 172 + 360*j
        label(draw, 48, top+27, name, 30)
        label(draw, 48, top+80, f"{row['frames']} 帧    /    F{row['calibration_frame']:03}", 22, DIM)
        if row['full_ratio'] is None:
            reason = ('画质未通过' if not row['quality_passed'] else '标定分数不同'
                      if not row['db_matched'] else '存在并发' if json.loads(row['overlap']) else '手机未过速度门槛')
            label(draw, 48, top+167, reason, 34, OLD)
        else:
            label(draw, 48, top+167, f"{row['full_ratio']:.2f}×", 57, NEW)
        label(draw, 48, top+238, f"实追 {row['nb_traced_spp']:.2f} 条 / 像素", 22, DIM)
        sources = [(out / f'{scene}-after.png', 'NeoBlender', 'nb', NEW),
                   ((out / row['records']).parent / f'{scene}-mid.png',
                    (f"Cycles ≤{row['cycles_spp']} spp" if row['cycles_threshold'] else
                     f"Cycles {row['cycles_spp']} spp"), 'cycles', OLD)]
        for k, (path, title, prefix, color) in enumerate(sources):
            left = 355+k*772
            with Image.open(path) as image:
                board.paste(image.convert('RGB').crop((x, y, x+747, y+278)), (left, top))
            seconds, db = row[prefix+'_seconds'], row[prefix+'_mid_db']
            label(draw, left, top+308, title, 24, color)
            label(draw, left+747, top+308, f'{seconds:.2f} 秒     /     {db:.3f} dB', 24, TEXT, 'rm')
    message = '每段单次隔离计时。' if single else '三次隔离计时取中位数。'
    message += 'Cycles 按分段逐帧累加，包含写 PNG 和编码，不计排队、启动和拼接。'
    if any(row['overlap'] != '[]' for row in data):
        message += '    检测到并发的镜头不列倍数。'
    label(draw, 48, 1285, message, 22, DIM)
    board.save(out / 'movie-times.png')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    parser.add_argument('scratch', type=Path)
    parser.add_argument('film', type=Path)
    parser.add_argument('--repeat', nargs='*', choices=PROFILES, default=[])
    parser.add_argument('--sheet', action='store_true', help='save the calibration contact sheet on macOS')
    parser.add_argument('--require-isolation', action='store_true',
                        help='reject a Cycles segment that overlapped another renderer')
    parser.add_argument('--single-trial', action='store_true',
                        help='require one isolated take and its clean record in log.txt instead of three trials')
    parser.add_argument('--reference-root', type=Path, help='shared Cycles references at SCENE/r2048/NNN.png')
    parser.add_argument('--cycles-root', type=Path, help='resume from an existing checkpoint directory')
    parser.add_argument('--samples', action='append', nargs=2, default=[], metavar=('SCENE', 'SPP'),
                        help='measured Cycles level for this movie, checked against every frame')
    parser.add_argument('--threshold', action='append', nargs=2, default=[], metavar=('SCENE', 'THRESHOLD'),
                        help='Cycles adaptive sampling, SPP is the maximum')
    parser.add_argument('--baseline', type=Path, help='original timing.csv, required for a phone ratio')
    args = parser.parse_args()
    profiles = {name: int(spp) for name, spp in args.samples}
    thresholds = {name: float(value) for name, value in args.threshold}
    if (set(profiles) | set(thresholds)).difference(PROFILES):
        parser.error('unknown scene')
    phone_limit = None
    if args.baseline:
        with args.baseline.open() as log:
            phone_limit, = (float(r['clip_s']) for r in csv.DictReader(log)
                            if r['scene'] == 'phone' and r['stage'] == 'before')
    data = []
    for name in PROFILES:
        source = args.cycles_root or args.results / 'cycles'
        if name in args.repeat:
            source /= 'repeat'
        row = compare(args.results, args.scratch, args.film, name, source, args.require_isolation, args.single_trial,
                      samples=profiles.get(name), phone_limit=phone_limit, reference_root=args.reference_root,
                      threshold=thresholds.get(name))
        row['records'] = os.path.relpath(source / (name + '.jsonl'), args.results)
        print(name, 'NeoBlender', row['nb_seconds'], 'Cycles', row['cycles_seconds'],
              'ratio', row['full_ratio'], 'common_reference_ratio', row['common_reference_ratio'],
              'overlap', row['overlap'])
        data.append(row)
    with (args.results / 'movie-times.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)

    if args.sheet:
        comparison_sheet(args.results, data, args.single_trial)
