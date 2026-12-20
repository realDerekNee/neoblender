"""Use the pre-registered R8 region, two vertical edges and centre. Never a scoring input."""
from pathlib import Path
import sys,json,csv,subprocess,hashlib
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter,maximum_filter
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
out=Path(__file__).resolve().parent
root=out.parent
ref=root/'references/perfume_glass/common.png'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return np.asarray(Image.open(p).convert("RGB"),float)
paths={'ref8192':ref}
for p in sorted((root/'stills').glob('perfume_glass-*/result.json')):
    m=json.loads(p.read_text())
    assert m['head']==(root/'revision.txt').read_text().strip()
    q=Path(m['row']['png'])
    assert sha(q)==m['png_sha256'] and sha(ref)==m['ref_sha256']
    paths[p.parent.name[14:]]=q
data={k:load(p) for k,p in paths.items()}
crops={'left':(505,304,550,475),'right':(710,304,775,475),'center':(550,304,710,475),'dark619':(619,393,678,462),'cap':(505,232,775,304),'reflection':(495,525,785,720)}
rows=[]
def analyze(rgb):
    y=rgb @ np.array([.2126,.7152,.0722])
    hp=y-gaussian_filter(y,1.1)
    peak=np.argwhere((hp>=45)&(hp==maximum_filter(hp,size=3)))
    return y,hp,peak
for region,(x,y,x1,y1) in crops.items():
    patch=lambda a: a[y:y1,x:x1]
    truth=patch(data['ref8192'])
    t,ht,p=analyze(truth)
    for name,a in data.items():
        z=patch(a)
        u,hu,q=analyze(z)
        d=cdist(p,q)
        i,j=linear_sum_assignment(np.where(d<=2,d,1.e6))
        a1,b1=linear_sum_assignment(np.where(d<=1,d,1.e6))
        rows.append(dict(trial=name,region=region,area=u.size,strong_pixels=int((u>199.99999).sum()),
                         hp45_pixels=int((hu>=45).sum()),hp45_peaks=len(q),matched_2px=int((d[i,j]<=2).sum()),matched_1px=int((d[a1,b1]<=1).sum()),
                         mae=float(abs(z-truth).mean()),rmse=float(np.mean((z-truth)**2)**.5),
                         off24=int((np.abs(z-truth).max(-1)>24).sum()),hf=float(hu.std())))
with (out/'highlights.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
# Diagnostic comparison via FFmpeg. Nearest neighbour, RGB24 and no overlay on rendered pixels.
if '--metrics-only' in sys.argv:sys.exit(0)
for name in paths:
    if name in ['ref8192','cycles'] or not name.endswith('-365'):continue
    names=['ref8192','cycles',name]
    target=out/f'200pct-{name}.png'
    cmd=['ffmpeg','-v','error','-y','-filter_complex_threads','1','-threads','1']
    for k in names:cmd+=['-hwaccel','none','-threads','1','-i',str(paths[k])]
    filters=';'.join(f'[{i}:v]format=rgb24,crop=300:496:490:224,scale=600:992:flags=neighbor,format=rgb24[p{i}]' for i in range(3))+';[p0][p1][p2]hstack=inputs=3'
    subprocess.run(cmd+['-filter_complex',filters,'-frames:v','1','-threads','1',str(target)],timeout=7,check=True)
    original=np.hstack([data[k][224:720,490:790] for k in names])
    assert np.array_equal(load(target),original.repeat(2,0).repeat(2,1))
    print(target,names)
