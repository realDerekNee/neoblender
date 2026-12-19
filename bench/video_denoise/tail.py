"""Film4 stop regression. Measure actual last-frame RGB, not the container thumbnail."""
import csv
from contextlib import ExitStack
from pathlib import Path
import subprocess as sp
import sys

from PIL import Image, ImageDraw
import numpy as np

from compare import BG, NEW, OLD, DIM, label, psnr, rms, W, H

ROI = (1130, 490, 1410, 870)
CROP = (848, 504, 1456, 776)


def measure(pic):
    rgb = np.asarray(pic, dtype='f')
    patch = np.asarray(pic.crop(ROI), dtype='f')
    return [rms(np.diff(patch, axis=0)), float(abs(np.diff(patch,axis=0)).mean()),
            rms(np.diff(rgb, axis=0)), rms(np.diff(rgb, axis=1))]


def panel(i, pair, vals):
    image = Image.new('RGB',(W,H),BG)
    d = ImageDraw.Draw(image)
    label(d,32,37,'NEOBLENDER    /    相机停下后的机身噪点',28)
    label(d,1886,37,f'F{i:03}   /   180     ·     1/10 速     原片 30 fps',24,DIM,'rm')
    for j,(tag,pic,color) in enumerate(zip(['修前','修后'],pair,[OLD,NEW])):
        x=960*j
        image.paste(pic.resize((960,540),Image.Resampling.LANCZOS),(x,76))
        d.rectangle((x+CROP[0]//2,76+CROP[1]//2,x+CROP[2]//2,76+CROP[3]//2),outline=color,width=2)
        label(d,x+30,116,tag,27,color)
        label(d,x+28,634,f'机身区域相邻行差值 RMS   {vals[j][0]:.2f}  级',21,color)
        image.paste(pic.crop(CROP).resize((960,424),Image.Resampling.LANCZOS),(x,656))
    d.line((959,76,959,H),fill=BG,width=3)
    return image


def main(before, after, still, dest):
    dest = Path(dest)
    dest.mkdir(parents=True,exist_ok=True)
    seq = []
    with ExitStack() as stack:
        readers=[stack.enter_context(sp.Popen(['ffmpeg','-v','error','-i',p,'-vf',
                 'select=gte(n\\,163)','-fps_mode','passthrough','-f','rawvideo','-pix_fmt','rgb24','-'],
                 stdout=sp.PIPE)) for p in (before,after)]
        writer=stack.enter_context(sp.Popen(['ffmpeg','-v','error','-y','-f','rawvideo',
            '-video_size','1920x1080','-pixel_format','rgb24','-framerate','3','-i','-',
            '-c:v','libx264','-preset','fast','-threads','4','-crf','12','-pix_fmt','yuv420p',
            '-movflags','+faststart',dest/'tail-slow.mp4'],stdin=sp.PIPE))
        for i in range(163,181):
            pair=[Image.frombytes('RGB',(W,H),r.stdout.read(W*H*3)) for r in readers]
            vals=[measure(pic) for pic in pair]
            thumb=panel(i,pair,vals)
            writer.stdin.write(thumb.tobytes())
            reference = Path(still)/f'{i:03}.png'
            if reference.exists():
                ref = np.asarray(Image.open(reference).convert('RGB'), dtype='f')
                for pic,v in zip(pair,vals):
                    v.append(psnr(np.asarray(pic,dtype='f')-ref))
            else:
                for v in vals:
                    v.append(None)
            seq.append([i,*vals[0],*vals[1]])
            if i==180:
                thumb.save(dest/'tail-mid.png')
                for pic,tag in zip(pair,['before','after']):
                    pic.save(dest/f'tail-{tag}.png')
        writer.stdin.close()
        assert writer.wait()==0
        for r in readers:
            assert not r.stdout.read(1) and r.wait()==0
    with (dest/'tail.csv').open('w') as stream:
        writer=csv.writer(stream)
        writer.writerow(['frame']+[tag+'_'+k for tag in ['before','after'] for k in
                         ['roi_dy_rms','roi_dy_mean_abs','dy_rms','dx_rms','psnr_to_still']])
        writer.writerows(seq)
    for line in seq[-3:]:
        print(line)
    assert seq[-1][6]<1.5*seq[-2][6], 'last-frame noise spike'


if __name__=='__main__':
    main(*sys.argv[1:])
