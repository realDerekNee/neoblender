"""Compare the timed film and native display separately, with the R17 regions projected by floor."""
from pathlib import Path
import os,csv,json,hashlib,sys
import numpy as np
from PIL import Image
import panels as pv
D,R=pv.D,pv.R
def display(path):
    rgb=Image.open(path).convert("RGB")
    assert rgb.size==(640,360)
    return np.asarray(rgb,float)
def grad(x):
    return np.concatenate([np.diff(x,axis=i).reshape(-1) for i in (0,1)])
def fingerprint(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
metrics=dict(inside=(309,196,339,231),right=(355,152,388,238),inner=(359,154,368,194),
    corner=(355,262,372,285),band=(355,285,372,360),reflection=(247,262,392,360),
    top=(247,262,392,285),left=(247,285,275,360),center=(275,285,355,360),rband=(355,285,392,360))
def write(name,rows):
    with (R/(name+'.csv')).open('w') as file:
        w=csv.DictWriter(file,fieldnames=rows[0].keys(),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def analyze(batch):
    ref=np.load(D/'perfume_glass-small.npy').astype(float)
    view=display(D/'mixed/p/display/ref8192.png')
    rows=[]
    for folder in sorted((D/batch/'p').iterdir()):
        if not (folder/'stats.json').exists():continue
        item=json.loads((folder/'stats.json').read_text())
        img=pv.img(folder)
        linear=np.fromfile(next(folder.glob('*.f32')),dtype='<f4').reshape(ref.shape).astype(float)
        native=display(img)
        side=folder.name[0] if folder.name[0].isupper() else 'Cycles'
        for name,(a,b,u,v) in metrics.items():
            sl=np.s_[b:v,a:u]
            y=native[sl];gt=view[sl];err=y-gt
            s=grad(gt);d=grad(y)
            row=dict(batch=batch,arm=side,seed=item['seed'],name=folder.name,region=name,
                x=a,y=b,u=u,v=v,mae=abs(err).mean(),off24=int((abs(err).max(-1)>24).sum()),
                gradient_gain=np.dot(s,d)/np.dot(s,s),gradient_rms=np.sqrt(np.square(d-s).mean()),
                rmse=np.sqrt(np.square(linear[sl]-ref[sl]).mean()),mean_delta=np.mean(linear[sl]-ref[sl]),
                display=fingerprint(img),linear=item['output'])
            rows.append(row)
    write(batch+'-parts',rows)
    for arm in sorted({r['arm'] for r in rows}):
        print(batch,arm,'mean/max MAE, linear RMSE avg, display gradient gain avg')
        for region in ('inside','right','corner','band','reflection'):
            sub=[r for r in rows if r['arm']==arm and r['region']==region]
            assert len(sub)==(1 if arm=='Cycles' else 6)
            print(region,*[round(f([r[k] for r in sub]),5) for f,k in [(np.mean,'mae'),(max,'mae'),(np.mean,'rmse'),(np.mean,'gradient_gain')]])
    pv.metrics=metrics
    pv.boxes['corner-band']=(346,257,385,360)
    pv.seeds=[1709,8867,3209] if batch.startswith('hold') else [73,389,607]
    labels=[('Ref 8192','ref'),('Cycles 512','cy'),('RGB 1536','A'),('Full' if batch.startswith('hold') else 'Tangent','B')]
    if any(r['arm']=='C' for r in rows):labels.append(('Contrast','C'))
    if any(r['arm']=='D' for r in rows):labels.append(('Full','D'))
    if batch.endswith('budget'):
        labels=[('Ref 8192','ref'),('Cycles 512','cy'),('RGB 1280','A'),('Full 1280','B'),('Full 1536','C')]
    if batch.endswith('balance'):
        labels=[('Ref 8192','ref'),('Cycles 512','cy'),('RGB 1536','A'),('Full 1408','B'),('Full 1536','C')]
    if batch.endswith('refresh'):
        labels=[('Ref 8192','ref'),('Cycles 512','cy'),('Full 1536','A'),('At 640','B')]
        if batch=='refresh':labels.append(('At 1280','C'))
    pv.panel(batch,batch,labels)
if __name__=='__main__':
    for batch in sys.argv[1:]:analyze(batch)
