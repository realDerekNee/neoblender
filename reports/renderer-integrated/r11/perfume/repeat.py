"""Re-score each probe via the frozen tonemap, using the same core scoring function."""
import subprocess,sys,csv,json
from pathlib import Path
from PIL import Image
import numpy as np
q=Path(__file__).resolve().parent
o=q.parent
sys.path[:0]=['bench/core']
sys.argv=['repeat.py',str(o.parents[1]/'core')]
import product_score
def rgb(p):return np.asarray(Image.open(p).convert('RGB'),dtype=np.int16)
def read(p):return json.loads((p/'result.json').read_text())['row']['png']
z='perfume_glass'
ref=product_score.Ref(o/'references'/z/'common.png')
control=ref.measure(read(o/'stills'/(z+'-cycles')))
rows=[]
decoder=product_score.pixels
for r in csv.DictReader((o/'linear/energy.csv').open()):
    if r['scene']!=z: continue
    name=r['trial']
    a=rgb(read(o/'stills'/name))
    b=np.frombuffer(subprocess.check_output(['.integrate/develop11',Path('.integrate/r11-cross/linear')/(name+'.f32'),name.split('-')[-1],o.parents[1]/'round1/scenes/perfume_glass.nb']),dtype='uint8').reshape(a.shape)
    d=np.abs(a-b)
    assert abs(d.mean()-float(r['repeat_mae']))<1e-10 and d.max()==int(r['repeat_max'])
    pos=np.unravel_index(d.argmax(),d.shape)
    product_score.pixels=lambda _:b.astype(float)/255.
    m=ref.measure(None)
    product_score.pixels=decoder
    ok=all(m[k]>=control[k] for k in ['psnr','ssim','edge_db']) and m['outliers']<=control['outliers']
    rows.append(dict(trial=name,mean=d.mean(),max=d.max(),changed=int((d.max(2)>0).sum()),above24=int((d.max(2)>24).sum()),worst_x=pos[1],worst_y=pos[0],dark_delta=d[393:462,619:678].mean(),**m,no_worse=ok))
assert len(rows)==3
with (q/'repeat.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
