"""Plot the three actual movie midpoints at native pixel size with their shared reference."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw

from compare import BG, DIM, NEW, OLD, TEXT, label


SHOTS = {'phone': ('多色手机', 568, 256), 'fast': ('红球过栏杆', 660, 393), 'detail': ('拉丝金属盘', 890, 163)}


def draw_sheet(out, references, rows):
    pad, width, height = 34, 608, 358
    page = Image.new('RGB', (1920, 1618), BG)
    draw = ImageDraw.Draw(page)
    label(draw, pad, 49, '视频降噪    /    同一张 Cycles 参考下的标定帧', 39)
    label(draw, pad, 104, '原尺寸裁切    ·    全图 RGB PSNR 保留颜色偏差    ·    倍数按两边计时成片的总时长计算', 23, DIM)
    for col, (name, color) in enumerate([('NeoBlender    /    temporal', NEW), ('Cycles    /    OIDN', OLD),
                                          ('Cycles    /    2048 spp 无降噪', TEXT)]):
        label(draw, pad+622*col, 165, name, 26, color)
    with (out/'runs.csv').open() as stream:
        runs = list(csv.DictReader(stream))
    for index, row in enumerate(rows):
        scene = row['scene']
        name, x, y = SHOTS[scene]
        mid = int(row['calibration_frame'])
        reference = references / scene / 'r2048' / f'{mid:03}.png'
        if hashlib.sha256(reference.read_bytes()).hexdigest() != row['reference_sha256']:
            raise ValueError('different reference')
        sources = [out/f'{scene}-after.png', (out/row['records']).parent/f'{scene}-mid.png', reference]
        top = 202+index*449
        for col, path in enumerate(sources):
            with Image.open(path) as picture:
                if picture.size != (1920, 1080):
                    raise ValueError('unexpected source size')
                page.paste(picture.convert('RGB').crop((x, y, x+width, y+height)), (pad+col*622, top))
        loc = top+height+35
        for col, key in enumerate(['nb', 'cycles']):
            seconds = float(row[key+'_seconds'])
            db = float(row[key+'_mid_db'])
            if col == 0:
                level = f"实追 {float(row['nb_traced_spp']):.2f} spp"
            else:
                level = ('上限 ' if row['cycles_threshold'] else '') + str(row['cycles_spp']) + ' spp'
            label(draw, pad+col*622, loc, f'{db:.5f} dB    /    {seconds:.2f} 秒    /    {level}', 22, [NEW, OLD][col])
        label(draw, pad+1244, loc, f'{name}    F{mid:03}', 23)
        ratio = row['common_reference_ratio']
        triple = sum(run['scene'] == scene for run in runs) == 3
        if ratio:
            if not triple or json.loads(row['overlap']):
                raise ValueError('ratio without isolated movie timing')
            caption = f'{float(ratio):.2f}×'
        elif json.loads(row['overlap']):
            caption = '并发干扰，仅供诊断'
        elif not triple:
            caption = '单次计时，仅供诊断'
        elif str(row['db_matched']) != 'True':
            caption = '标定分数不同'
        else:
            caption = '未报倍数'
        label(draw, pad+1244+width, loc, caption, 28, TEXT, 'rm')
    label(draw, pad, 1570, '同分仅指各片标定帧。列出倍数的镜头取 Neo 三次独占中位数。Cycles 含写 PNG 和编码，未计分段启动与拼接。', 22, DIM)
    page.save(out/'shared.png')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('out', type=Path)
    cli.add_argument('references', type=Path)
    opts = cli.parse_args()
    with (opts.out/'movie-times.csv').open() as src:
        draw_sheet(opts.out, opts.references, list(csv.DictReader(src)))
