"""Compare fixed-exposure images against the production 512-sample linear reference."""
from pathlib import Path
import csv, json, sys, struct
import numpy as np
from PIL import Image, ImageDraw, ImageFont

captures, refs, out = map(Path, sys.argv[1:4])
labels=sys.argv[4:]
rows=[]
font=ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc',17)
for name in ('classroom','monster','flat'):
    capture=captures/name
    record=json.loads((capture/'scene.json').read_text())
    dim=record['width'], record['height']
    def beauty(path):
        with path.open('rb') as f:
            w,h=struct.unpack('<II',f.read(8))
            pixels=np.fromfile(f, '<f4', w*h*3).reshape(h,w,3)
        assert np.isfinite(pixels).all()
        if (w,h)==dim: return pixels.astype(float)
        return np.stack([np.asarray(Image.fromarray(x).resize(dim,Image.Resampling.BOX)) for x in pixels.transpose(2,0,1)],axis=2).astype(float)
    def display(rgb):
        c=np.maximum(rgb*2**record['exposure'],0.)
        return 255*(c/(1+c))**(1/2.2)
    src=refs/name/'init21'
    settings=json.loads((src/'cycles_probe512.json').read_text())
    assert settings['spp']==512
    ref=beauty(src/'cycles_probe512-0.aov')
    plots=[('Cycles 512 spp',display(ref))]
    for label in labels:
        a,b=[beauty(capture/(label+'-'+str(i)+'.aov')) for i in (0,1)]
        x=(a+b)*.5
        diff=display(x)-display(ref)
        rows.append(dict(scene=name,model=label,cycles=ref.mean(),neo=x.mean(),
                    mean_pct=100.*(x.mean()/ref.mean()-1.),linear_nrmse_pct=100.*np.linalg.norm(x-ref)/np.linalg.norm(ref),
                    display_MAE=np.mean(abs(diff)),display_RMS=np.mean(diff**2)**.5))
        plots.append((label.capitalize()+'  2 x 96 spp',display(x)))
    w,h=dim
    canvas=Image.new('RGB',((w+10)*len(plots)+10,h+55),'#111923')
    draw=ImageDraw.Draw(canvas)
    for i,(label,x) in enumerate(plots):
        left=10+i*(w+10)
        draw.text((left,12),label,font=font,fill='#f1f6fc')
        canvas.paste(Image.fromarray(np.clip(x+.5,0,255).astype(np.uint8)),(left,43))
    canvas.save(out/(name+'-cycles.png'))
w=csv.DictWriter(sys.stdout,fieldnames=rows[0])
w.writeheader()
w.writerows(rows)
