"""Display-only pixel plots from the 1080 diagnostics. No 720 frame was completed."""
import csv,hashlib,json,shutil
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import numpy as np
r=Path(__file__).resolve().parent
d=r/'evidence/glassOnly'
assert __debug__ and shutil.disk_usage(r).free>4*2**30
m=json.loads((d/'manifest.json').read_text())
assert not m['rc'] and m['owner']==json.loads((d/'input.json').read_text())['owner']
hashes={p:h for p,_,h in m['files']}
old=r.parent/'r19/evidence/perfumeInst'
om=json.loads((old/'manifest.json').read_text())
assert not om['rc']
hashes.update({p:h for p,_,h in om['files'] if p.startswith('ref/')})
rois=dict(inside=(619,393,678,462),edge=(710,304,775,475),reflection=(495,525,785,720))
rows=[]
for i,seed in enumerate([17431,7927],1):
    source=['ref/256-233.png',f'post{i}/2.png']
    orig=[]
    for f in source:
        f=(old if f.startswith('ref/') else d)/f
        assert hashlib.sha256((f).read_bytes()).hexdigest()==hashes['/'.join(f.parts[-2:])]
        img=Image.open(f)
        assert img.size==(1920,1080)
        orig.append(np.array(img.convert('RGB')))
    for tag,b in rois.items():
        x,y,u,v=[(s*3+int(j>1))//2 for j,s in enumerate(b)]
        w,h=(u-x)*2,(v-y)*2
        chart=Image.new('RGB',(2*w+12,h+34),(25,25,30))
        pen=ImageDraw.Draw(chart)
        imgs=[]
        for j,(a,txt) in enumerate(zip(orig,('R19 ref','Neo 12'))):
            raw=a[y:v,x:u]
            imgs.append(raw)
            zoom=np.repeat(np.repeat(raw,2,axis=0),2,axis=1)
            pos=j*(w+12)
            chart.paste(Image.fromarray(zoom),(pos,34))
            pen.text((pos+2,6),(txt+' 256 / 233' if j==0 else txt+' / '+str(seed)),font=ImageFont.load_default(size=12),fill='white')
        name=f'uniform-{tag}-{seed}.png'
        chart.save(r/name)
        file_hash=hashlib.sha256((r/name).read_bytes()).hexdigest()
        for j,img in enumerate(imgs):
            yval=img.astype(float)@[.2126,.7152,.0722]
            rows.append(dict(file=name,owner=m['owner'],roi=tag,seed=seed,engine=('cycles','neo')[j],x=x,y=y,u=u,v=v,
                mean=yval.mean(),p99=np.percentile(yval,99),edge95=np.percentile(np.abs(np.diff(yval)),95),
                source=hashes[source[j]],chart=file_hash))
with (r/'uniform-windows.csv').open('w') as fp:
    t=csv.DictWriter(fp,fieldnames=list(rows[0]),lineterminator='\n')
    t.writeheader()
    t.writerows(rows)
