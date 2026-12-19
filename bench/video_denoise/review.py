"""Show full shots plus the critical pixels at native scale or higher.

python3 review.py phone before.mp4 temporal.mp4 still_dir results [phone_reference_workdir] [--previous-round]
For phone, before is the first temporal version. For the two other shots
it is the original pipeline, because version one was equal to still rendering.
"""
from contextlib import ExitStack
from pathlib import Path
import subprocess as sp
import sys
import csv
import numpy as np
from parity import REGIONS as SCORE_REGIONS, score, read

from PIL import Image, ImageDraw
from compare import BG, DIM, H, NEW, OLD, SPECS, TEXT, W, label

# 640 x 390 crops at native and double zoom. Never resize different
# sources by different amounts.
REGIONS = {
    'phone': ((735,230,640,390), (922,474,320,195)),
    'fast': ((642,374,640,390), (800,753,320,195)),
    'detail': ((821,186,640,390), (1010,247,320,195)),
}
CAPTIONS = {
    'phone': ('镜头圈与白机身', '白机身右侧扫光'),
    'fast': ('红球遮挡与重现', '栏杆与地面倒影'),
    'detail': ('刻线和细槽', '移动高光'),
}


def panel(name, index, images, previous=False):
    title,count,_,_=SPECS[name]
    im=Image.new('RGB',(W,H),BG)
    d=ImageDraw.Draw(im)
    label(d,27,36,'NEOBLENDER    /    '+title,26)
    label(d,1890,36,f'F{index:03}  /  {count-1:03}       ·       1/4 速',25,DIM,'rm')
    baseline='上轮成片' if previous else ('上轮时序' if name=='phone' else '修前视频')
    for j,(src,legend,color) in enumerate(zip(images,[baseline,'本轮时序','64 spp 静帧'],[OLD,NEW,TEXT])):
        x=640*j
        label(d,x+23,92,legend,25,color)
        im.paste(src.resize((640,360),Image.Resampling.LANCZOS),(x,120))
        for k,(u,v,w,h) in enumerate(REGIONS[name]):
            d.rectangle((x+u//3,120+(v+round(75*h/390))//3,x+(u+w)//3,120+(v+round(315*h/390))//3),outline=color,width=1)
            y=530+290*k
            # Full width and the middle 240 px of height, matching the overlay.
            view=src.crop((u,v,u+w,v+h)).resize((640,390),Image.Resampling.NEAREST)
            im.paste(view.crop((0,75,640,315)),(x,y))
            label(d,x+23,y-26,CAPTIONS[name][k]+('  ·  原像素' if not k else '  ·  2×'),20,DIM)
    for x in (639,1279):
        d.line((x,76,x,1060),'#314557',2)
    return im


def sweep(index, images, work):
    """Cross-check the sweep against a second, higher-sample reference."""
    _, x0, y0, x1, y1 = SCORE_REGIONS['phone']
    base = 'phone-ref' if index == 105 else 'gt-512-phone'
    ref = read(work / base / f'{index:03}.png')
    for stage, image in zip(['previous', 'temporal', 'still'], images):
        err = np.asarray(image, dtype=np.float32) - ref
        yield index, stage, score(err), score(err[y0:y1,x0:x1])


def render(name,before,video,stills,out,work=None,*,previous=False):
    _,count,fps,_=SPECS[name]
    out.mkdir(exist_ok=True,parents=True)
    rows=[]
    focus=107 if name=='phone' else 12
    with ExitStack() as stack:
        readers=[stack.enter_context(sp.Popen(['ffmpeg','-loglevel','error','-threads','2','-i',p,
            '-pix_fmt','rgb24','-f','rawvideo','-'],stdout=sp.PIPE)) for p in (before,video)]
        writer=stack.enter_context(sp.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo',
            '-pixel_format','rgb24','-video_size','1920x1080','-framerate',str(fps/4),'-i','-',
            '-c:v','libx264','-pix_fmt','yuv420p','-threads','4','-preset','fast','-crf','12',
            '-movflags','+faststart',out/(name+'-slow.mp4')],stdin=sp.PIPE))
        for index in range(count):
            images=[Image.frombytes('RGB',(W,H),reader.stdout.read(W*H*3)) for reader in readers]
            with Image.open(stills/f'{index:03}.png') as still:
                images.append(still.convert('RGB'))
            if name=='phone' and work and 105 <= index <= 109:
                rows.extend(sweep(index, images, work))
            pair=panel(name,index,images,previous)
            if index==focus:
                pair.save(out/f'{name}-focus.png')
            if index==count//2:
                images[0].save(out/f'{name}-before.png')
                images[1].save(out/f'{name}-after.png')
            writer.stdin.write(pair.tobytes())
        writer.stdin.close()
        assert writer.wait()==0
        for reader in readers:
            assert not reader.stdout.read() and reader.wait()==0


    if rows:
        with (out/'sweep-512.csv').open('w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['frame', 'stage', 'psnr_db', 'band_db'])
            writer.writerows(rows)


if __name__=='__main__':
    args = sys.argv[2:]
    previous = args[-1:] == ['--previous-round']
    render(sys.argv[1], *map(Path, args[:-1] if previous else args), previous=previous)
