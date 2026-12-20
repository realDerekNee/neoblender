"""Compare the oracle, controlled gaps, and the archived full-resolution draw."""
from pathlib import Path
import csv
import sys

import numpy as np
from PIL import Image,ImageDraw
from visibility import agx,font,paste

ROOT = Path(sys.argv[1])
HIST = Path(sys.argv[2])
BOX = np.s_[274:314,168:312]
ANN = '#afc2d1'
INK = '#eff4fa'
MINT = '#64dbbd'


def stack(folder, prefix, shape, count, crop=None, dtype='<f4'):
    frames = np.stack([np.fromfile(folder/f'{prefix}_{i}.f{64 if dtype=="<f8" else 32}', dtype)
                       .reshape(*shape,3) for i in range(count)]).astype(np.float64)
    assert np.isfinite(frames).all()
    return frames if crop is None else frames[(slice(None),)+crop]


def rms(x):
    return np.mean(x**2)**.5


def save(name, rows):
    with (ROOT/(name+'.csv')).open('w') as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def board(name, title, subtitle, groups, zoom, columns):
    h,w = groups[0][1][0].shape[:2]
    pad,head = 26,88
    page = Image.new('RGB',(pad+len(columns)*(w*zoom+pad),head+len(groups)*(h*zoom+58)+16),'#131d27')
    draw = ImageDraw.Draw(page)
    draw.text((pad,15),title,font=font(24),fill=INK)
    draw.text((pad,54),subtitle,font=font(16),fill=ANN)
    for i,(label,images) in enumerate(groups):
        y=head+i*(h*zoom+58)
        for j,pixels in enumerate(images):
            x=pad+j*(w*zoom+pad)
            draw.text((x,y+4),label+'   /   '+columns[j],font=font(17),fill=MINT if j==0 else INK)
            draw.text((x+w*zoom,y+4),f'{pixels.mean():.5f}',anchor='ra',font=font(16),fill=ANN)
            paste(page,agx(pixels),x,y+33,zoom)
    page.save(ROOT/(name+'.png'))


def control(key):
    data={}
    if key=='witness':
        shape,roi,dims,factor=(48,96),np.s_[19:29,34:62],(10,28),14
    else:
        shape,roi,dims,factor=(135,240),np.s_[96:120,62:118],(24,56),8
    variants=['touch','air','overlap']
    for variant in variants+['floorfirst']:
        data['FP64',variant]=stack(ROOT/'oracle',key+'_'+variant,dims,2,dtype='<f8')
    for mode,name in [('physics','CPU'),('metal','Metal'),('product','CPU R5'),('metal-product','Metal R5')]:
        if key=='witness' and 'product' in mode:continue
        for engine,sub in [('Cycles','cycles'),('Neo','before')]:
            for v in variants:
                folder=ROOT/mode/sub
                if not (folder/(key+'_'+v+'_1.f32')).is_file():continue
                data[engine+' '+name,v]=stack(folder,key+'_'+v,shape,2,roi)
    rows=[]
    groups=[]
    for label in dict.fromkeys(k[0] for k in data):
        if not all((label,v) in data for v in variants):continue
        means=[data[label,v].mean(0) for v in variants]
        groups.append((label,means))
        for v,x in zip(variants,means):
            m=data[label,v]
            truth=data['FP64',v].mean(0)
            rows.append(dict(engine=label,state=v,mean=x.mean(),seed0=m[0].mean(),seed1=m[1].mean(),
                        red=x[...,0].mean(),green=x[...,1].mean(),blue=x[...,2].mean(),
                        vs_fp64_pct=100*rms(x-truth)/rms(truth) if rms(truth)>0 else '',
                        half_difference=rms(m[0]-m[1])*.5,abs_change_air=rms(means[0]-means[1]),
                        mean_touch_less_air=(means[0]-means[1]).mean()))
    save(key,rows)
    board(key, '全反射黑底对照' if key=='witness' else 'f04   棱镜底部接触区',
          f'同一接收面与相机    /    AgX 0 EV    /    最近邻 {factor}×    /    右侧数字为线性 RGB 均值',
          groups,factor,['共面','上移 0.2 mm','穿入 2 mm'])


def original():
    def get(folder,count):return stack(folder,'f04',(360,640),count)
    ref=get(HIST/'reference',2)
    cyc=get(HIST/'target/cycles',3)
    neo=get(next((HIST/'target').glob('*0392f81*')),3)
    fp=stack(ROOT/'oracle','original_touch',(40,144),2,dtype='<f8')
    truth=fp.mean(0)
    def chroma(x):
        return x-x.mean(axis=-1,keepdims=True)
    support = np.sum(chroma(fp[0])*chroma(fp[1]))
    assert support > 0
    def signal(x):
        # A white floor has no colour. Independent reference halves avoid
        # the positive noise term that would come from squaring one film.
        return 100*np.sum(chroma(x)*chroma(truth))/support
    groups=[]
    rows=[]
    entries=[('共面',ref,cyc,neo)]
    air=ROOT/'full/air'
    if (air/'target/neo/f04_2.f32').exists():
        entries.append(('上移 0.2 mm',get(air/'reference',2),get(air/'target/cycles',3),get(air/'target/neo',3)))
    for name,reference,control,candidate in entries:
        mean=reference.mean(0)
        for side,frames in [('Neo',candidate),('Cycles',control),('Cycles-ref',reference)]:
            strip=frames[(slice(None),)+BOX]
            for seed,img in enumerate([*frames,frames.mean(0)]):
                err=np.square(img-mean)
                rows.append(dict(state=name,engine=side,seed=str(seed) if seed<len(frames) else 'avg',
                    nrmse_pct=100*rms(img-mean)/rms(mean),crop_mean=img[BOX].mean(),chroma_projection_pct=signal(img[BOX]),
                    crop_vs_fp64_pct=100*rms(img[BOX]-truth)/rms(truth),
                    crop_error_fraction_pct=100*err[BOX].sum()/err.sum() if err.sum() else '',
                    crop_seed_spread_pct=100*rms(strip[0]-strip[1])*.5/rms(truth)))
        groups.append((name,[mean[BOX],candidate.mean(0)[BOX]]))
    save('full',rows)
    board('original','f04   原图 640 × 360   /   接触区 x 168–311，y 274–313',
          '固定曝光 AgX 0 EV    /    最近邻 5×    /    第二行的高度变化只用于诊断',
          groups,5,['Cycles Metal  2 × 1024','Neo Metal  3 × 128'])
    board('independent','f04   原始共面场景   /   独立 CPU 对照',
          '双精度参考为单次散射 GGX，未套用产品滤波或钳制。上下三行视角、裁切和曝光完全相同。',
          [('独立双精度',[truth]),('Cycles Metal',[ref.mean(0)[BOX]]),('Neo Metal',[neo.mean(0)[BOX]])],
          8,['AgX 0 EV    /    最近邻 8×'])
    if len(entries)==2:
        _,ar,ac,an=entries[-1]
        t=get(ROOT/'full/touch/target/neo',3)
        save('rerun',[dict(name=s,max_delta=np.max(abs(x-y)),rms_delta=rms(x-y),
               roi_rms_delta=rms((x-y)[BOX]),roi_mean_delta=np.mean((x-y)[BOX]))
               for s,x,y in [('replay',neo.mean(0),t.mean(0)),('Cy touch-air',ref.mean(0),ar.mean(0)),
                        ('Neo touch-air',t.mean(0),an.mean(0)),('Cy emit touch-air',cyc.mean(0),ac.mean(0))]])
        diff=np.abs(ref.mean(0)-ar.mean(0))
        nrd=np.abs(t.mean(0)-an.mean(0))
        board('change','共面与 0.2 mm 间隙的绝对差   /   接触区',
              '差值在场景线性 RGB 中计算，两行统一放大 4 倍后经 AgX 显示。包含采样噪声及微小位移。',
              [('Cycles Metal',[4*diff[BOX]]),('Neo Metal',[4*nrd[BOX]])],8,['4 × |共面 − 抬高|   /   8×'])


if __name__=='__main__':
    for key in ['witness','f04']:control(key)
    original()
