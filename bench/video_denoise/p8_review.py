"""Compare the archived P8 trial, current video and control stills at 3x zoom.

Usage: python3 p8_review.py archive_rgba_dir current_rgba_dir output_dir
Each input directory contains candidate.rgba, reference.rgba and still.rgba.
"""
from pathlib import Path
import subprocess as sp
import sys

import numpy as np
from PIL import Image, ImageDraw

from compare import BG, DIM, H, NEW, OLD, TEXT, W, label
from parity import metrics


def read(path):
    return np.fromfile(path, np.uint8).reshape(17, 128, 192, 4)[..., :3]


def render(archive, current, out):
    video = read(current / 'candidate.rgba')
    still = read(current / 'still.rgba')
    ref = read(current / 'reference.rgba')
    if not (np.array_equal(ref, read(archive/'reference.rgba'))
            and np.array_equal(still, read(archive/'still.rgba'))):
        raise ValueError('The reference or still differs from the physics audit')
    panels = [(read(archive/'candidate.rgba'), '审查时的时序', OLD),
              (video, '本轮时序', NEW), (still, '当前 64 spp 静帧', TEXT)]
    command = ['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pixel_format', 'rgb24',
               '-video_size', '1920x1080', '-framerate', '6', '-i', '-', '-c:v', 'libx264',
               '-threads', '3', '-crf', '12', '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
               out/'p8-slow.mp4']
    history = [None]*3
    with sp.Popen(command, stdin=sp.PIPE) as proc:
        for i in range(17):
            image = Image.new('RGB', (W, H), BG)
            d = ImageDraw.Draw(image)
            label(d, 36, 50, '物理审查 P8   /   移动遮挡与投影', 36)
            label(d, 1876, 52, f'F{i:02}   /   16       ·       6 帧/秒', 26, DIM, 'rm')
            for k, (source, name, color) in enumerate(panels):
                x = k*640 + 32
                label(d, x, 127, name, 28, color)
                row, history[k] = metrics(i, source[i], still[i], ref[i].astype(float),
                                          (48, 32, 144, 96), history[k])
                error = abs(source[i].astype(float) - ref[i])
                heat = Image.fromarray(np.clip(error*12, 0, 255).astype(np.uint8))
                image.paste(Image.fromarray(source[i]).resize((576,384), 0), (x,164))
                label(d, x, 585, '与 256 spp 参考的绝对差  × 12', 20, DIM)
                image.paste(heat.crop((0,16,192,112)).resize((576,288), 0), (x,615))
                label(d, x, 957, f"PSNR     {row['video_db']:.2f} dB", 26, color)
                if i:
                    label(d, x, 1011, f"运动区 MAE  {row['video_moving_mae']:.3f}      "
                          f"时间 RMS  {row['video_temporal_rmse']:.3f}", 22, TEXT)
            if i == 8:
                image.save(out/'p8-focus.png')
            proc.stdin.write(image.tobytes())
        proc.stdin.close()
        assert proc.wait() == 0


if __name__ == '__main__':
    render(*map(Path, sys.argv[1:]))
