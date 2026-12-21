"""Lossless nearest-neighbour 200% inspections of actual AgX frames. No rendering."""
import os,sys,csv,json,hashlib
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from review_aov import stats,read_film
D=Path(os.environ.get('R2_DATA',Path(__file__).resolve().parent))
R=Path(os.environ.get('R2_OUT',D/'tables'));R.mkdir(exist_ok=True)
seeds=[73,389,607]
boxes={'inside':(293,174,351,244),'edge':(346,137,397,246),'reflection':(247,258,393,360)}
metrics={'inside':(309,196,339,231),'edge':(355,152,388,238),'inner':(359,154,368,194),'reflection':(247,262,393,360)}
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def img(folder):
    p,=folder.glob('*.png')
    r=json.loads((folder/'stats.json').read_text())
    assert r['output']==sha(next(folder.glob('*.f32'))) and r['ref']==sha(D/'perfume_glass-small.npy')
    return p
def actual(batch,arm,seed):
    p,=sorted((D/batch/'p').glob(f'{arm}??-{seed}'))[:1]
    return img(p)
def panel(tag,batch,items):
    font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',14)
    rows=[]
    files={}
    for seed in seeds:
        for name,case in items:
            if case=='ref':p=D/'mixed/p/display/ref8192.png'
            elif case=='raw':p=D/f'mixed/p/display/raw-{seed}.png'
            elif case=='cy':p=img(D/batch/'p'/'cy')
            elif case in ('lazy','reflect'):p=img(D/f'mirrorguide/p/{case}-{seed}')
            elif case in ('full','integrated'):p=img(D/f'pairedguide/p/{case}-{seed}')
            else:p=actual(batch,case,seed)
            im=Image.open(p).convert('RGB')
            assert im.size==(640,360)
            files[name,seed]=im
            row=dict(seed_row=seed,version=name,source=str(p.relative_to(D)),display_sha=sha(p))
            if case!='ref':
                for metric,box in metrics.items():
                    diff=np.asarray(im.crop(box),float)-np.asarray(files['Ref 8192',seed].crop(box),float)
                    row[metric+'_mae']=np.abs(diff).mean()
                    if metric=='reflection':
                        hf=np.hstack([np.diff(diff.mean(-1),n=2,axis=a).flatten() for a in (0,1)])
                        row['hf_p99']=np.percentile(abs(hf),99)
            rows.append(row)
    with (R/(tag+'-display.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for row in rows for k in row)),lineterminator='\n')
        w.writeheader();w.writerows(rows)
    for roi,(a,b,c,d) in boxes.items():
        w,h=2*(c-a),2*(d-b)
        W=w+8;H=h+8
        sheet=Image.new('RGB',(50+len(items)*W,31+len(seeds)*H),(19,23,30))
        pen=ImageDraw.Draw(sheet)
        test=[]
        for i,(title,case) in enumerate(items):
            x=50+i*W
            assert pen.textlength(title,font=font)<W
            pen.text((x+w//2,16),title,font=font,fill='#eef0f4',anchor='mm')
            for j,seed in enumerate(seeds):
                y=31+j*H
                if i==0:pen.text((24,y+h//2),str(seed),font=font,fill='#a6c9fa',anchor='mm')
                crop=files[title,seed].crop((a,b,c,d))
                sheet.paste(crop.resize((w,h),Image.Resampling.NEAREST),(x,y))
                test.append(((x,y,x+w,y+h),np.asarray(crop).repeat(2,axis=0).repeat(2,axis=1)))
        out=R/(tag+'-'+roi+'.png')
        sheet.save(out)
        with Image.open(out) as check:
            for box,rgb in test:assert np.array_equal(np.asarray(check.crop(box)),rgb)
        print(out.name,len(test),'verified')
if __name__=='__main__':
    panel('guides','detail',[('Ref 8192','ref'),('Raw','raw'),('Ideal','full'),('Traced','integrated')])
    panel('variants','detail',[('Ref 8192','ref'),('Cycles 512','cy'),('Neo','A'),('Guides','B'),('Detail','C'),('Both','D')])
    if (D/'mirrorguide/p').exists():panel('mirror','mirrorguide',[('Ref 8192','ref'),('Raw','raw'),('Standard','lazy'),('Reflection','reflect')])
    if len(sys.argv)>1:panel('final',sys.argv[1],[('Ref 8192','ref'),('Cycles 512','cy'),('Neo 192','A'),('Speed','C'),('Detail 192','B'),('Detail 384','D')])
    if len(sys.argv)>2:panel('corner',sys.argv[2],[('Ref 8192','ref'),('Cycles 512','cy'),('Neo 320','A'),('Speed 320','B'),('Detail 320','C')])
