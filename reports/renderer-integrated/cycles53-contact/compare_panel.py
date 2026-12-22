"""Prepare the numeric comparison chart and copy the four original pixel windows with ffmpeg."""
import argparse
import csv
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from rescore import measure, pixels


def panel(trial, run, variant, evidence, target):
    files = [trial/'reference.png', trial/'cycles-1709.png',
             run/'baseline-1709/agx.png', run/f'{variant}-1709/agx.png']
    boxes = [pixels(p)[608:704, 480:752] for p in files]
    rows = [x for x in csv.DictReader(evidence.open()) if x['region']=='shadow']
    for name, img in zip(['baseline', variant], boxes[2:]):
        key, = [r for r in rows if r['arm']==name and r['seed']=='1709']
        assert abs(float(key['rmse'])-measure(img,boxes[0])['rmse']) < 1e-12
    width = 1760
    fontdir = Path('/System/Library/Fonts')
    head, primary, light, teal, blue = '#0D2434', '#132C3C', '#547080', '#016960', '#226BA0'
    chart = Image.new('RGB', (width,1180), '#F7FAFB')
    draw = ImageDraw.Draw(chart)

    def text(x,y,value,size=27,color=primary,anchor='lm',numeric=False):
        name = 'Supplemental/DIN Alternate Bold.ttf' if numeric else 'STHeiti Medium.ttc'
        face = ImageFont.truetype(str(fontdir / name), size)
        draw.text((x,y),value,font=face,fill=color,anchor=anchor)

    draw.rectangle([0,0,width,146], fill=head)
    text(48,48,'音箱阴影  /  共面出射修复前后',43,'white')
    text(48,104,'Mac mini 画质诊断    ·    种子 1709    ·    固定框 (480, 608)    ·    272 × 96 原像素，近邻放大 3 倍',26,'#D3E5F0')
    points=[(48,218),(896,218),(48,577),(896,577)]
    for index,((x,y),title,box) in enumerate(zip(points,[
            'Studio 参考图', 'Cycles 5.3 Metal 存图','Neo 冻结基线','Neo 共面候选'],boxes)):
        text(x,y-34,title,29)
        if index == 0:
            text(x+816,y-34, '2 × 256 样本',26,light,'rm')
        else:
            rmse = measure(box,boxes[0])['rmse']
            text(x+816,y-34, f'RMSE  {rmse:.5f}',29,teal if index==3 else blue,'rm',True)
    draw.line((48,896,width-48,896),fill='#B4C8D1',width=2)
    text(48,944,'固定框显示误差',30)
    text(width-48,944,'RMSE 越低越好    ·    历史 Cycles 只供对照，不用于正式认证',24,light,'rm')
    seeds=[365,2027,7919,1709,8867,3209]
    for i,seed in enumerate(seeds):
        col=348+231*i
        if seed==1709:
            draw.rectangle((col-100,974,col+100,1159),fill='#E1EEEF')
        text(col,998,str(seed),28,light,'mm',True)
        for j,(name,value,colr) in enumerate([('Cycles 存图','cycles',blue),('Neo 基线','baseline',primary),('Neo 候选',variant,teal)]):
            y=1041+44*j
            if i==0:
                text(48,y,name,25,colr)
            r,=[r for r in rows if r['arm']==('baseline' if j<2 else variant) and int(r['seed'])==seed]
            text(col,y,"%.4f"%float(r['cycles' if j==0 else 'rmse']),29,colr,'mm',True)
    with tempfile.TemporaryDirectory(dir=target.parent,prefix='.panel-') as scratch:
        table=Path(scratch)/'table.png'
        chart.save(table)
        cmd=['ffmpeg','-nostdin','-v','error','-y','-i',str(table)]
        filters=[]
        for i,(path,(x,y)) in enumerate(zip(files,points)):
            cmd+=['-i',str(path)]
            previous='[0:v]' if i==0 else f'[p{i}]'
            filters.append(f'[{i+1}:v]format=rgb24,crop=272:96:480:608,scale=816:288:flags=neighbor,format=rgb24[b{i}]')
            filters.append(f'{previous}[b{i}]overlay={x}:{y}:format=rgb[p{i+1}]')
        subprocess.run(cmd+['-filter_complex',';'.join(filters),'-map','[p4]','-frames:v','1','-pix_fmt','rgb24',str(target)],check=True)
    proof=pixels(target)
    for (x,y),box in zip(points,boxes):
        assert np.array_equal(box.repeat(3,0).repeat(3,1), proof[y:y+288,x:x+816])


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('trial',type=Path)
    p.add_argument('run',type=Path)
    p.add_argument('variant')
    p.add_argument('evidence',type=Path)
    p.add_argument('png',type=Path)
    a=p.parse_args()
    panel(a.trial,a.run,a.variant,a.evidence,a.png)
