"""Quarter-speed comparison of the actual RGB movies selected by movie_times.py."""
from contextlib import ExitStack
import csv
from pathlib import Path
import subprocess
import sys

from PIL import Image, ImageDraw

from compare import BG, DIM, H, NEW, OLD, SPECS, W, label
from cycles_movie import PROFILES

# Top-left corner of a native-resolution detail view in each 1080p frame.
CROPS = {
    'phone': (374, 342, '镜头圈与机身扫光'),
    'fast': (496, 579, '遮挡、投影与地面倒影'),
    'detail': (662, 240, '刻线和反射'),
}
OUTPUT_FPS = 30


def panel(row, frame, sources):
    scene = row['scene']
    title, count, _, _ = SPECS[scene]
    u, v, focus = CROPS[scene]
    result = Image.new('RGB', (W, H), BG)
    d = ImageDraw.Draw(result)
    label(d, 24, 43, title, 31)
    if row['overlap'] != '[]':
        label(d, W//2, 43, 'Cycles 计时有并发，耗时仅供参考', 22, OLD, 'mm')
    label(d, W-24, 43, f"指定画质档    /    1/4 速    /    F{frame:03}  ·  {count-1:03}", 24, DIM, 'rm')
    d.line((20, 83, W-20, 83), '#304256', 2)
    d.line((20, 83, 20+int((W-40)*(frame+1)/count), 83), NEW, 2)
    for j, (image, name, color, field) in enumerate(zip(
            sources, ('NeoBlender', f"Cycles   {row['cycles_spp']} spp"), (NEW, OLD), ('nb', 'cycles'))):
        x = 12+j*960
        label(d, x+12, 120, name, 27, color)
        label(d, x+924, 120, f"整段   {float(row[field+'_seconds']):.2f} 秒", 23, DIM, 'rm')
        result.paste(image.resize((928, 522), Image.Resampling.LANCZOS), (x+4, 155))
        box = (u, v, u+928, v+306)
        d.rectangle(tuple(round(q*928/W)+(x+4 if k%2 == 0 else 155) for k, q in enumerate(box)),
                    outline=color, width=2)
        label(d, x+12, 717, focus+'    /    原像素', 22, DIM)
        result.paste(image.crop(box), (x+4, 754))
    return result


def compare_clip(directory, row, writer):
    name = row['scene']
    spp, count, rate, _ = PROFILES[name]
    if (int(row['cycles_spp']), int(row['frames']), int(row['fps'])) != (spp, count, rate):
        raise ValueError(f'wrong profile for {name}')
    repeats, remainder = divmod(4 * OUTPUT_FPS, rate)
    if remainder:
        raise ValueError('cannot repeat frames without changing speed')
    paths = [directory, (directory/row['records']).parent]
    with ExitStack() as stack:
        readers = [stack.enter_context(subprocess.Popen(
            ['ffmpeg', '-nostdin', '-v', 'error', '-threads', '2', '-i', path/f'{name}-rgb.mp4',
             '-pix_fmt', 'rgb24', '-f', 'rawvideo', '-'], stdout=subprocess.PIPE)) for path in paths]
        for frame in range(count):
            shots = [Image.frombytes('RGB', (W, H), r.stdout.read(W*H*3)) for r in readers]
            output = panel(row, frame, shots)
            if frame == count // 2:
                output.save(directory/f'{name}-cycles.png')
            raw = output.tobytes()
            for _ in range(repeats):
                writer.write(raw)
        for r in readers:
            if r.stdout.read() or r.wait():
                raise ValueError(f'wrong length or decoding failure for {name}')


def main(directory):
    with (directory/'movie-times.csv').open() as f:
        rows = list(csv.DictReader(f))
    if [r['scene'] for r in rows] != list(PROFILES):
        raise ValueError('expected one timed movie pair for each profile')
    output = directory/'cycles-review.mp4'
    with subprocess.Popen([
        'ffmpeg', '-nostdin', '-v', 'error', '-y', '-f', 'rawvideo', '-pixel_format', 'rgb24',
        '-video_size', f'{W}x{H}', '-framerate', str(OUTPUT_FPS), '-i', '-', '-c:v', 'libx264',
        '-preset', 'fast', '-threads', '4', '-crf', '13', '-pix_fmt', 'yuv420p',
        '-movflags', '+faststart', output], stdin=subprocess.PIPE) as writer:
        for row in rows:
            compare_clip(directory, row, writer.stdin)
        writer.stdin.close()
        if writer.wait():
            raise RuntimeError('review encoding failed')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
