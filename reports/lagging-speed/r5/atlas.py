"""Locate R4 speaker failures in the original pixel grid, with no R5 inputs."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import numpy as np, csv, json, hashlib, sys
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def load(folder):
 s=json.loads((folder/'stats.json').read_text())
 f,=folder.glob('*.f32')
 assert sha(f)==s['output']
 a=np.fromfile(f,dtype='<f4').reshape((720,1280,3)).astype(float)
 assert np.isfinite(a).all()
 return a
def writecsv(path,rs):
 with path.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rs[0],lineterminator='\n');w.writeheader();w.writerows(rs)
def view(rgb):
 x=np.maximum(rgb,0)
 x=x/(1+x)
 y=np.where(x<=.0031308,12.92*x,1.055*x**(1/2.4)-.055)
 return Image.fromarray(np.rint(255*np.clip(y,0,1)).astype('uint8'))
def sq(x,gt):return ((x-gt)**2).mean(2)
def tiles(m):return m.reshape(45,16,80,16).mean(axis=(1,3))
def outside():
 m=np.ones((720,1280),bool);m[65:110,468:824]=False
 return m
def analyze(base,out):
 folder=base/'short4/s'
 ref=np.load(base/'speaker_light.npy').astype(float)
 neo=[load(folder/x) for x in ['E04-365','E10-2027','E16-7919']]
 cy=load(folder/'cy-0')
 nr=tiles(np.mean([sq(x,ref) for x in neo],0))**.5; cr=tiles(sq(cy,ref))**.5
 m=tiles(outside())==1
 ids=sorted(zip(*np.where(m)),key=lambda yx:-nr[yx])
 ranks={k:n for n,k in enumerate(ids,1)}
 all_ids=sorted(np.ndindex(nr.shape),key=lambda x:-nr[x])
 img=view(ref);d=ImageDraw.Draw(img)
 d.rectangle((468,65,823,109),outline='#55e2ff',width=1)
 red=set(ids[:72]);yellow=set(all_ids[:72])
 rows=[]
 for k,q in enumerate(all_ids):
  y,x=map(lambda z:int(z)*16,q)
  rows.append(dict(x=x,y=y,rank=k+1,outside_rank=ranks.get(q,''),neo=nr[q],cycles=cr[q],delta=nr[q]-cr[q]))
  if q in red or q in yellow:d.rectangle((x,y,x+15,y+15),outline='#ff4d58' if q in red else '#ffd862',width=2)
 writecsv(out/'tiles.csv',rows)
 img.save(out/'worst.png')
 print('72 overall/touch strip',len(yellow-red),'outside/min',nr[ids[71]],'worse',sum(nr[t]>cr[t] for t in red))
 print('outside p99',np.percentile(nr[m],99),np.percentile(cr[m],99))
 print('outside worst',[(q[1]*16,q[0]*16,round(nr[q],4),round(cr[q],4))for q in ids[:16]])
if __name__=='__main__':analyze(*map(Path,sys.argv[1:]))
