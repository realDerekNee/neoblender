"""Build a d110 contact sheet from measured linear AOVs, without exposure fitting."""
import csv
from pathlib import Path
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont

material, root, original, out = map(Path, sys.argv[1:5])
sys.path.insert(0, str(material.resolve() / 'bench/material_nodes'))
from gates import assess


def color(path):
    return np.fromfile(path, '<f4', offset=8).reshape(3, 128, 228, 3)[0].astype(float)


def product(name, seed=0):
    return color(root / 'neo64/actual-rr-hair' / f'{name}-{seed}.aov')


def pair(n):
    if n == 32768:
        return (pair(8192) + pair('8192x')) / 2
    seeds = (124, 165) if n == '8192x' else (42, 83)
    return np.array([np.fromfile(root / f'ref{n}/base/{i}.exr.Combined.f32', '<f4')
                     .reshape(128, 228, 3).astype(float) for i in seeds])


def blocks(v):
    return v.reshape(4, 32, 4, 57, 3).mean((1, 3))


font=lambda n,b=False:ImageFont.truetype('/System/Library/Fonts/Hiragino Sans GB.ttc',n,index=int(b))
def show(v):
 q=np.maximum(v,0)
 return Image.fromarray(np.uint8(np.round(255*(q/(1+q))**(1/2.2)))).resize((456,256),Image.Resampling.BILINEAR)
pooled = np.mean([product(tag, i) for tag in ('e8192', 'extra8192') for i in (0, 1)], axis=0)
source = [('R7',64,color(original)), ('R8',64,product('h64')),
          ('R8',1024,product('h1024')), ('R8',32768,pooled)]
w=1472
img=Image.new('RGB',(w,1533),'#10161e')
dr=ImageDraw.Draw(img)
dr.text((32,23),'d110　大象先生',font=font(31,True),fill='#ecf2ff')
dr.text((1432,30),'HERO 相机　　第 190 帧　　228 × 128',font=font(19),fill='#9eacbf',anchor='ra')
for i,k in enumerate(['Cycles　线性图均值','Metal　前三行取种子 117','每个分区偏差最大的通道']):
 dr.text((32+480*i,90),k,font=font(23,True),fill='#d5e8ef')
rows=[]
for j,(ver,spp,x) in enumerate(source):
 y=136+j*343
 references=pair(spp)
 a=references.mean(axis=0)
 measures=assess(*references,x)
 description=f"{ver}     {spp} spp" if spp<32768 else "R8　两端各 4 × 8192 spp"
 metric=f"双侧误差比  {measures['ratio']:.3f}" if spp<32768 else f"像素 NRMSE  {100*np.linalg.norm(x-a)/np.linalg.norm(a):.2f}%"
 dr.text((32,y),description,font=font(21,True),fill='#f1f5ff')
 dr.text((512,y),f"能量  {measures['energy_pct']:+.2f}%　 {metric}",fill='#e9eff8',font=font(20))
 dr.text((992,y),f"最大绝对偏差  {measures['worst_tile_channel_pct']:.2f}%　 门槛 6%",fill='#e9eff8',font=font(20))
 y+=36
 img.paste(show(a),(32,y));img.paste(show(x),(512,y))
 t=100*(blocks(x)-blocks(a))/np.maximum(blocks(a),a.mean()*.05)
 for h in range(4):
    for b in range(4):
        r=t[h,b]
        z=np.argmax(abs(r))
        v=float(r[z])
        col='#7b342d' if v>6 else '#354c80' if v < -6 else '#1e443f'
        tx,ty=992+b*114,y+h*64
        dr.rounded_rectangle((tx,ty,tx+110,ty+60),radius=5,fill=col)
        dr.text((tx+55,ty+29),'RGB'[z]+f' {v:+.1f}%',font=font(17,True),fill='#f0f4ff',anchor='mm')
        rows.append([ver,spp,b,h,*r])
dr.text((32,1507),'前三行 Cycles 取种子 42、83 均值，最后一行两端各取四张均值。数值取自未经降噪的线性 RGB。绿色表示分区达到 6% 门槛，红色偏亮，蓝色偏暗。',fill='#99b2c4',font=font(18),anchor='ls')
img.save(out/'d110.png')
with (out/'tiles.csv').open('w') as f:
 w=csv.writer(f,lineterminator='\n');w.writerow('version spp x y R G B'.split());w.writerows(rows)
