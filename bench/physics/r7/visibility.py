"""Independent seed pairs measure coherent differences in display space."""
import sys,json,csv
from pathlib import Path
import numpy as np
from PIL import Image
root,out = map(Path,sys.argv[1:])
rows=[]
for scene in ('classroom','monster','flat'):
    p=root/scene
    info=json.loads((p/'scene.json').read_text())
    def load(label):
        def read(i):
            a=np.fromfile(p/f'{label}-{i}.aov','<f4',offset=8)
            return a.reshape(3,info['height'],info['width'],3)[0].astype(float)
        return np.stack([read(i) for i in [0,1]])
    x,y=map(load,['reciprocal','directional'])
    def display(a):
        # Fixed common display for paired inspection, same exposure on both.
        a=np.maximum(0,a*2**info['exposure'])
        return 255*(a/(1+a))**(1/2.2)
    def tiles(a):
        h,w=info['height']//8,info['width']//8
        return a[:,:h*8,:w*8].reshape(2,h,8,w,8,3).mean((2,4))
    d=tiles(display(x)-display(y))
    stable=np.maximum(0,np.sign(d[0]*d[1])*np.minimum(abs(d[0]),abs(d[1]))).max(-1)
    rows.append(dict(scene=scene,mean_pct=100*(x.mean()/y.mean()-1),
                     coherent_tile_rms=np.sqrt(max(0,(d[0]*d[1]).mean())),
                     stable_tiles_gt_4=int((stable>4).sum()),tiles=stable.size,
                     peak_tile_code=stable.max()))
    a,b=display(x.mean(0)),display(y.mean(0))
    img=Image.fromarray(np.uint8(np.clip(np.concatenate([a,b,abs(a-b)*4],axis=1)+.5,0,255)))
    img.resize((img.width*2,img.height*2),Image.Resampling.NEAREST).save(out/(scene+'.png'))
w=csv.DictWriter(sys.stdout,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
