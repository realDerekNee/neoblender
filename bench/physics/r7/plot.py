"""Publish a paired chart with a common R7 scale and explicit R6 scales."""
import csv, sys
from pathlib import Path
from PIL import Image, ImageFont, ImageDraw
root=Path(sys.argv[1])
data=list(csv.DictReader((root/'scan.csv').open()))
assert len(data)==130
canvas=Image.new('RGB',(1512,1110),'#f5f7fa')
g=ImageDraw.Draw(canvas)
def font(k,bold=False):
    return ImageFont.truetype('/System/Library/Fonts/STHeiti '+('Medium' if bold else 'Light')+'.ttc',k)
def label(x,y,v,k=18,col='#1a2f43',anchor='lm',bold=False):
    g.text((x,y),v,font=font(k,bold),fill=col,anchor=anchor)
label(50,53,'高粗糙度下，R7 的 104 个测点均在 2% 以内',39,bold=True)
label(51,105,'线性 RGB 均值相对 Cycles 的偏差    ·    每档 2 × 2,048 样本    ·    0.50 至 1.00，步长 0.02',22,'#51677c')
label(50,165,'测试',21,bold=True)
label(350,165,'R6    每组纵轴独立',22,'#a54923',bold=True)
label(955,165,'R7    统一纵轴 ±2%',22,'#086d64',bold=True)
def pct(v):
    return f'{v:+.0f}%' if v else '0'
for idx,(key,name,lo,hi) in enumerate([('front','玻璃 · 正面照明',0,800),('back','玻璃 · 背面照明',-60,0),('metal','粗金属',-2,8),('transmission','Principled 透射',-50,0)]):
    top=202+idx*222
    g.rounded_rectangle((34,top-7,1478,top+201),12,fill='white')
    label(55,top+40,name,24,bold=True)
    rows=[list(r.values()) for r in data if r['case'].startswith(key)]
    assert len(rows)==26
    for j,r in enumerate((.78,.94)):
        marker=rows[round((r-.5)*50)]
        label(56,top+94+35*j,f'{r:.2f}   {float(marker[2]):+.2f}%   →  {float(marker[4]):+.2f}%',16,'#53667a')
    for x,a,b,col,ix in [(350,lo,hi,'#bc5a2d',2),(955,-2,2,'#077e70',4)]:
        def y(v):
            return top+24+(b-v)*131/(b-a)
        for v in (a,(a+b)/2,b):
            yy=y(v)
            g.line((x,yy,x+480,yy),fill='#acbccb' if v==0 else '#e2e8ee',width=2)
            label(x+495,yy,pct(v),16,'#4b6178')
        for i in [0,5,10,14,17,22,25]:
            xx=x+i*19.2
            g.line((xx,top+24,xx,top+155),fill='#d4dde6' if i in (14,22) else '#f0f3f6')
            label(xx,top+178,f'{.5+i*.02:.2f}',15,'#23354b' if i in (14,22) else '#708295','mm')
        pts=[(x+i*19.2,y(float(v[ix]))) for i,v in enumerate(rows)]
        g.line(pts,fill=col,width=4,joint='curve')
        for i,(xx,yy) in enumerate(pts):
            r=6 if i in (14,22) else 2
            g.ellipse((xx-r,yy-r,xx+r,yy+r),fill=col)
canvas.save(root/'roughness.png')
