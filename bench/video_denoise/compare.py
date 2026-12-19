"""Decode two actual deliverables and compare every frame with an independent still sequence.

python3 bench/video_denoise/compare.py phone before.mp4 after.mp4 still_dir output_dir
Stills are RGB PNGs named 000.png, 001.png, ... at 1920 x 1080.
"""
import csv
from functools import lru_cache
from pathlib import Path
import subprocess as sp
import sys
from contextlib import ExitStack

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 1920, 1080
BG = '#10171f'
TEXT, DIM, OLD, NEW = '#f2f7fc', '#aac0d2', '#ffac6b', '#5ee3c1'
SPECS = {
    'phone': ('多色手机 · 镜头圈与钛边', 181, 30, (176, 108, 720, 318)),
    'fast': ('高速横移 · 遮挡与重现', 25, 24, (582, 330, 800, 354)),
    'detail': ('拉丝金属 · 细槽与刻线', 25, 24, (893, 244, 640, 283)),
}


@lru_cache(None)
def font(size):
    return ImageFont.truetype('/System/Library/Fonts/Hiragino Sans GB.ttc', size)


def label(draw, x, y, text, size=25, color=TEXT, anchor='lm'):
    draw.text((x,y), text, font=font(size), fill=color, anchor=anchor)


def rms(x):
    return float(np.sqrt(np.mean(np.square(x,dtype=np.float32),dtype=np.float64)))


def psnr(x):
    return 20*np.log10(255./rms(x)) if x.any() else float('inf')


def metrics(err, last, roi):
    x,y,w,h = roi
    crop = err[y:y+h,x:x+w]
    return [psnr(err), psnr(crop), rms(err-last) if last is not None else None,
            rms(np.diff(crop,axis=0)), int(abs(err).max())]


def panel(name, i, images, spec):
    title,count,fps,(x,y,w,h) = spec
    im = Image.new('RGB',(W,H),BG)
    d = ImageDraw.Draw(im)
    label(d,28,38,'NEOBLENDER    /    '+title,26)
    label(d,1894,38,f'{i:03}  /  {count-1:03}      ·      1/4 速     原片 {fps} fps',24,DIM,'rm')
    for j,(pic,color,legend) in enumerate(zip(images,[OLD,NEW],['修前','修后'])):
        xx = j*960
        im.paste(pic.resize((960,540),Image.Resampling.LANCZOS),(xx,76))
        d.rectangle((xx+x//2,76+y//2,xx+(x+w)//2,76+(y+h)//2),outline=color,width=1)
        d.rounded_rectangle((xx+20,92,xx+109,136),8,BG)
        label(d,xx+37,113,legend,24,color)
        im.paste(pic.crop((x,y,x+w,y+h)).resize((960,424),Image.Resampling.LANCZOS),(xx,656))
        label(d,xx+24,635,f'{legend}      /      局部放大  {1920/w:.1f}×',19,color)
    d.line((959,76,959,1080),fill=BG,width=3)
    return im


def chart(path, name, data):
    title,count,*_ = SPECS[name]
    canvas = Image.new('RGB',(1800,980),BG)
    d = ImageDraw.Draw(canvas)
    label(d,64,65, title+'    /    逐帧对照',39)
    label(d,64,123,'对照同机位 64 spp 静帧，比较解码后的 RGB。下图统计视频与静帧的差值在相邻帧间变化了多少。',23,DIM)
    for i,(text,color) in enumerate([('修前',OLD),('修后',NEW)]):
        x=1400+i*154
        d.line((x,63,x+43,63),color,6)
        label(d,x+57,61,text,23,color)
    for row,(index,caption) in enumerate([(0,'相对静帧的 PSNR  /  dB     ↑'),(2,'相邻帧残差变化  /  RGB 灰阶均方根     ↓')]):
        top=224+row*387
        label(d,64,top-43,caption,25)
        values=np.array([[r[1+index+5*i] for r in data] for i in range(2)],dtype=float)
        finite=values[np.isfinite(values)]
        hi=max(1,float(np.ceil(finite.max()))) if len(finite) else 1
        lo=max(0,float(np.floor(finite.min()))-1) if len(finite) and not row else 0
        if hi<=lo: hi=lo+1
        def pt(i,v):
            return (134+1590*i/(count-1),top+258-258*(v-lo)/(hi-lo))
        for v in np.linspace(lo,hi,5):
            y=pt(0,v)[1]
            d.line((134,y,1724,y),'#2b3846',2)
            label(d,112,y,f'{v:.1f}',19,DIM,'rm')
        for f in range(0,count,30 if count>100 else 4):
            x,y=pt(f,lo)
            label(d,x,y+22,str(f),19,DIM,'mm')
        for i,vals in enumerate(values):
            color=(OLD,NEW)[i]
            pts=[pt(k,v) for k,v in enumerate(vals) if np.isfinite(v)]
            if len(pts)>1: d.line(pts,color,4,joint='curve')
            if np.isinf(vals).any():
                label(d,1717,top-42,'修后完全一致的帧不绘制无穷值   ·   '+str(np.isinf(vals).sum())+' 帧',20,color,'rm')
    label(d,1726,942,'帧号从 0 开始',19,DIM,'rm')
    canvas.save(path)


def main(name, before, after, still, dest, work=None):
    spec = SPECS[name]
    _,count,fps,roi = spec
    out = Path(dest)
    out.mkdir(exist_ok=True,parents=True)
    data=[]
    columns=['frame']+[k+'_'+j for k in ['before','after'] for j in
            ['psnr_to_still','crop_psnr_to_still','residual_delta_rmse','crop_dy_rmse','max_abs']]
    with ExitStack() as stack:
        readers=[stack.enter_context(sp.Popen(['ffmpeg','-loglevel','error','-threads','2','-i',p,
            '-pix_fmt','rgb24','-f','rawvideo','-'],stdout=sp.PIPE)) for p in (before,after)]
        writer=stack.enter_context(sp.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo',
            '-pixel_format','rgb24','-video_size','1920x1080','-framerate',str(fps/4),'-i','-',
            '-c:v','libx264','-pix_fmt','yuv420p','-threads','4','-preset','fast','-crf','12',
            '-movflags','+faststart',str(out/(name+'-slow.mp4'))],stdin=sp.PIPE))
        last=[None,None]
        for i in range(count):
            ref=np.array(Image.open(Path(still)/f'{i:03}.png').convert('RGB'),dtype='i2')
            row=[i]
            images=[]
            for j,reader in enumerate(readers):
                buf=reader.stdout.read(W*H*3)
                if len(buf)!=W*H*3: raise ValueError('truncated video '+str(i))
                err=np.frombuffer(buf,np.uint8).reshape(H,W,3)-ref
                row.extend(metrics(err,last[j],roi))
                last[j]=err
                images.append(Image.frombytes('RGB',(W,H),buf))
            data.append(row)
            pair=panel(name,i,images,spec)
            if i==count//2:
                pair.save(out/(name+'-mid.png'))
                images[0].save(out/(name+'-before.png'))
                images[1].save(out/(name+'-after.png'))
            if work and name == 'phone' and i % 30 == 15:
                for j, stage in enumerate(['before','after']):
                    directory=Path(work)/('phone-'+stage)
                    directory.mkdir(exist_ok=True)
                    images[j].save(directory/f'{i:03}.png')
            writer.stdin.write(pair.tobytes())
        writer.stdin.close()
        assert writer.wait()==0
        for r in readers:
            assert not r.stdout.read(1) and r.wait()==0
    with (out/(name+'.csv')).open('w') as f:
        csvout=csv.writer(f)
        csvout.writerow(columns)
        csvout.writerows(data)
    chart(out/(name+'-curve.png'),name,data)
    for label_,series in zip(columns,np.array(data,dtype='f').T):
        print(name,label_,np.nanmin(series),np.nanmedian(series),np.nanmax(series))


if __name__ == '__main__':
    main(*sys.argv[1:])
