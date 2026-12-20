"""Review frames outside calibration. The display scores never select a rendering profile."""
import argparse
import csv
from pathlib import Path

from PIL import Image, ImageDraw

from compare import BG, DIM, NEW, OLD, TEXT, label
from quality import read, shared_scores


# Native pixel windows centered on the moving highlight, reflection and grooves.
WINDOWS = {'phone': ('多色手机', 109, 765, 252), 'fast': ('红球', 24, 1293, 482),
           'detail': ('金属盘', 22, 1042, 142)}


def draw_check(root):
    with (root/'other-frames.csv').open() as stream:
        records = {r['scene']: r for r in csv.DictReader(stream)}
    page = Image.new('RGB', (1920, 1618), BG)
    draw = ImageDraw.Draw(page)
    label(draw, 34, 50, '标定以外    /    同一套参数换一帧', 39)
    label(draw, 34, 105, '三张独立参考均未参与选档。下方图像按原尺寸裁切，PSNR 和边缘分数均针对全图。', 24, DIM)
    for column, (text, color) in enumerate([('NeoBlender    /    temporal', NEW), ('Cycles    /    OIDN', OLD),
                                           ('Cycles    /    512 spp 无降噪', TEXT)]):
        label(draw, 34+622*column, 165, text, 26, color)
    for i, (scene, (name, frame, x, y)) in enumerate(WINDOWS.items()):
        row = records[scene]
        if int(row['frame']) != frame or int(row['truth_spp']) != 512:
            raise ValueError('unexpected control frame or sample budget')
        directory = root/'other-frames'/scene
        sources = [directory/'neo.png', directory/'cycles.png', directory/'r512'/f'{frame:03}.png']
        scores = shared_scores(*(read(source) for source in sources))
        if any(abs(value - float(row[key])) > 1e-6 for key, value in scores.items()):
            raise ValueError(f'{scene} control and table differ')
        top = 202 + i * 449
        for column, source in enumerate(sources):
            with Image.open(source) as image:
                if image.size != (1920, 1080):
                    raise ValueError('control frame has the wrong dimensions')
                crop = image.convert('RGB').crop((x, y, x+608, y+358))
                page.paste(crop, (34+622*column, top))
        for column, prefix in enumerate(('nb', 'cycles')):
            psnr, edge = scores[prefix+'_db'], scores[prefix+'_edge_db']
            label(draw, 34+622*column, top+393, f'全图 {psnr:.3f} dB    /    边缘 {edge:.3f} dB',
                  23, [NEW, OLD][column])
        label(draw, 1278, top+393, f'{name}    F{frame:03}', 23)
        delta = scores['nb_db'] - scores['cycles_db']
        label(draw, 1886, top+393, f'{delta:+.3f} dB', 29, TEXT, 'rm')
    label(draw, 34, 1570, '右下角的差值为 Neo 减去 Cycles 的全图分数。负值表示该帧 Cycles 更接近参考图。', 22, DIM)
    page.save(root/'other-frames.png')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    draw_check(parser.parse_args().results)
