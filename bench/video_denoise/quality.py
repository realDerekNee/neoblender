"""Calibrate both movies against a single high-sample Cycles reference per shot.

Usage: python3 bench/video_denoise/quality.py scratch original_film results [--review] [--previous-round]
Uses results/<scene>-{before,after}.png from compare.py plus sparse movie samples.
With --review, use the three midpoints written by review.py instead.
"""
import csv
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import sobel
from skimage.metrics import structural_similarity

from compare import BG, NEW, OLD, TEXT, DIM, ImageDraw, label


def read(path):
    return np.array(Image.open(path).convert('RGB'), dtype=np.float32)


def cycles_reference(work, film, scene, frame, root=None):
    """Resolve once for both engines. An explicit high-spp set must be complete."""
    if root is not None:
        return root / scene / 'r2048' / f'{frame:03}.png'
    return (film / 'q/cycref_f90.png' if scene == 'phone' else
            work / f'cy-{scene}' / 'r512' / f'{frame:03}.png')


def shared_scores(neo, cycles, reference):
    """Raw display PSNR determines parity. Do not subtract bias before pricing."""
    import math

    def score(image):
        if reference.ndim != 3 or reference.shape[2] != 3 or image.shape != reference.shape:
            raise ValueError('expected two registered RGB images and the same RGB reference')
        error = image.astype(np.float64) - reference
        bias = error.mean(axis=(0, 1))
        mse = np.mean(error**2)
        if not np.isfinite(mse):
            raise ValueError('non-finite image')
        _, edge, ssim = measure(image, reference)
        return dict(db=10*math.log10(65025/mse) if mse else math.inf,
                    edge_db=edge, ssim_y=ssim,
                    bias_r=float(bias[0]), bias_g=float(bias[1]), bias_b=float(bias[2]),
                    centered_rmse=float(np.sqrt(max(0., mse - np.mean(bias**2)))))

    return {engine + '_' + key: value for engine, image in [('nb', neo), ('cycles', cycles)]
            for key, value in score(image).items()}


def gray(rgb):
    return rgb @ np.array([.2126, .7152, .0722], dtype=np.float32)


def measure(a, ref):
    x, y = gray(a), gray(ref)
    diff = (a-ref)**2
    mask = np.hypot(sobel(y, axis=0), sobel(y, axis=1)) > 80
    return [round(float(10*np.log10(65025/m)), 4) if m else float('inf')
            for m in (diff.mean(), diff[mask].mean())] + [
                round(float(structural_similarity(x, y, data_range=255)), 5)]


def sheet(out, shots):
    image = Image.new('RGB', (1920, 1250), BG)
    d = ImageDraw.Draw(image)
    label(d, 34, 53, 'NEOBLENDER     /     成片与接近画质的 Cycles 档位对照', 38)
    label(d, 34, 112, '两边使用同一张 Cycles 高采样参考图计算全帧 PSNR。右列选分数最接近中列的实测档。图中为原尺寸像素裁切。', 24, DIM)
    for row, (title, xy, pics) in enumerate(shots):
        y = 165+row*360
        label(d, 34, y, title, 23)
        for col, (name, path, db) in enumerate(pics):
            x = 30+col*625
            x0, y0 = xy
            crop = Image.open(path).convert('RGB').crop((x0,y0,x0+610,y0+255))
            image.paste(crop, (x,y+28))
            label(d, x, y+309, f'{name}   ·   {db:.2f} dB', 21, [OLD, NEW, TEXT][col])
    image.save(out/'cycles.png')


def main(work, film, out, review=False, previous=False):
    rows, shots = [], []
    for scene, frame, title, xy in [
            ('phone', 90, '多色手机   /   F090', (163, 108)),
            ('fast', 12, '高速横移   /   F012', (661, 400)),
            ('detail', 12, '拉丝金属   /   F012', (856, 198))]:
        phone = scene == 'phone'
        cyc = work/('cy-'+scene)
        pic = f'{frame:03}.png'
        ref = read(film/'q/nbref_f90.png' if phone else work/(scene+'-ref')/pic)
        cref = read(cycles_reference(work, film, scene, frame))
        files = [out/(scene+'-before.png'),out/(scene+'-after.png'),
                 film/'q/nb64_f90.png' if phone else work/(scene+'-still')/pic]
        imgs = []
        for stage, path in zip(['before','after','still'], files):
            scores = measure(read(path), cref)
            rows.append([scene,frame,'NeoBlender',stage,64,*scores,None,'Cycles'])
            imgs.append((stage, path, scores[0]))
        still = imgs.pop()
        times = {}
        for line in (work/('cy-'+scene+'.log')).read_text().splitlines():
            if 'CYCLESJSON ' in line:
                timing = json.loads(line.split('CYCLESJSON ')[1])
                if timing['frame'] == frame and timing['oidn']:
                    times[timing['spp']] = round(timing['seconds'],4)
        levels = {int(p.name):p/pic for p in cyc.iterdir() if p.name.isdigit() and (p/pic).exists()}
        if phone:
            for n in [4,8,16,32]:
                src = {4:'cycles4',32:'cycles32b'}.get(n,'cyc_spp'+str(n))
                levels.setdefault(n,film/src/'film_cycles_f090.png')
        choices = []
        for n, path in sorted(levels.items()):
            scores = measure(read(path),cref)
            rows.append([scene,frame,'Cycles','oidn',n,*scores,times.get(n),'Cycles'])
            choices.append((f'Cycles   {n} spp',path,scores[0]))
        closest = min(choices,key=lambda p:abs(p[2]-imgs[-1][2]))
        before = '上轮成片' if previous else ('上轮时序' if phone and review else '修前')
        shots.append((title,xy,[(before, *imgs[0][1:]),('本轮成片' if previous else '修后', *imgs[1][1:]),closest]))
        print(scene, 'still', still[2], 'after',imgs[-1][2], 'closest',closest[0],closest[2])
        print('Reference to reference',measure(ref,cref))
    # Only compare.py creates the sparse movie samples. Never pick up
    # samples from an earlier render when evaluating the three-panel reviews.
    samples = [] if review else sorted((work/'phone-ref').glob('*.png'))
    for path in samples:
        i = int(path.stem)
        for stage, base in [('before','phone-before'),('after','phone-after'),('resident','anchors')]:
            scores = measure(read(work/base/path.name),read(path))
            rows.append(['phone',i,'NeoBlender',stage,64,*scores,None,'NeoBlender diagnostic'])
    with (out/'quality.csv').open('w') as f:
        writer = csv.writer(f)
        writer.writerow(['scene','frame','engine','mode','requested_spp','psnr','edge_psnr','ssim_y','cycles_png_s','reference'])
        writer.writerows(rows)
    sheet(out,shots)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:4]), review='--review' in sys.argv[4:], previous='--previous-round' in sys.argv[4:])
