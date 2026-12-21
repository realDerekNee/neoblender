"""Verify native linear and display images. The registered coordinates live only in this report."""
from atlas import *
from statistics import median
import math
spec=json.loads(Path(__file__).with_name('regions.json').read_text())
boxes=spec['boxes']
def native(p):
 im=Image.open(p).convert('RGB')
 assert im.size==(1280,720)
 return np.asarray(im).astype(np.int32)
def dot(a,b):
 return sum((np.diff(a,axis=i)*np.diff(b,axis=i)).sum().item() for i in [0,1])
def bounds(rect):
 x,y,u,v=rect
 return np.s_[y:v,x:u]
def measure(img,disp,ref,ref8):
 err=sq(img,ref);bm=tiles(err);extra=outside()
 diag=dict(strip_rmse=err[~extra].mean()**.5,outside=err[extra].mean()**.5,p99=np.percentile(bm,99)**.5,
           outside_p99=np.percentile(bm[tiles(extra)==1],99)**.5,border=err[bounds(spec['border'])].mean()**.5)
 items={}
 for name,rect in boxes.items():
  sl=bounds(rect); x=img[sl];b=ref[sl];cur=disp[sl];u=ref8[sl]
  n=dot(cur,u);d=dot(u,u);e=dot(b,b)
  items[name]=dict(error=err[sl].mean()**.5,grad=n/d if d else None,grad_num=n,grad_den=d,
       linear_grad=dot(x,b)/e if e else None,mean_diff=(x-b).mean(),sse=int(((cur-u)**2).sum()),absolute90=bool(d>0 and n*10>=d*9))
 return diag,items
def read(folder,ref,ref8):
 stats=json.loads((folder/'stats.json').read_text())
 png,=folder.glob('*.png')
 display=native(png);rgb=load(folder)
 d,regions=measure(rgb,display,ref,ref8)
 return dict(d,linear=stats['output'],display=sha(png),noise=stats['noise_pct'],bias=stats['bias_pct'],worst=stats['worst_pct'],first=stats['first_ms'],warm=(stats['warm_ms'] if stats.get('measured_ms',stats.get('hot',{}).get('ms')) else ''),last=([stats['first_ms']]+(stats['measured_ms'] if 'hot' not in stats else stats['hot']['ms']))[-1],seed=stats['seed'],ticket=stats['ticket']),regions
def scorebatch(base,target,name,out,tag=None):
 ref=np.load(base/'speaker_light.npy').astype(float); gt=native(base/'speaker_light.png')
 digest=sha(base/'speaker_light.npy')
 c,cal=read(target/'cy-0',ref,gt)
 r=[];g=[]
 for folder in sorted(target.iterdir()):
  if not (folder/'stats.json').exists():continue
  data=json.loads((folder/'stats.json').read_text());iscyc=folder.name=='cy-0'
  assert data['ref']==digest and data['ticket']==c['ticket']
  a,b=read(folder,ref,gt) if not iscyc else (c,cal)
  label=folder.name[0] if not iscyc else 'Cycles'
  if tag and label not in tag: continue
  head=dict(batch=name,arm=label,run=folder.name,ticket=c['ticket'],seed=a['seed'])
  join=lambda t:dict(head,**{k:v for k,v in t.items() if k not in head})
  passed=0;nr=0;ng=0
  for box,u in b.items():
   control=cal[box]
   rmse_ok=bool(u['error']<=control['error'])
   den=u['grad_den']
   assert den==control['grad_den']
   u['gradient_ok']=bool(den and (u['absolute90'] or 50*(control['grad_num']-u['grad_num'])<=den))
   u['minimum']=min(.90,control['grad']-.02)if den else None
   both=rmse_ok and u['gradient_ok']
   passed+=both;nr+=rmse_ok;ng+=u['gradient_ok']
   r.append(join(dict(box=box,**u,cycles_error=control['error'],cycles_grad=control['grad'],rmse_ok=rmse_ok,both=both)))
  allok=a['noise']<=c['noise'] and all(abs(q['bias'])<=2 and q['worst']<=3 for q in [a,c])
  g.append(join(dict(a,cycles_warm=c['warm'],cycles_last=c['last'],cycles_first=c['first'],cycles_noise=c['noise'],
       cycles_outside=c['outside'],cycles_p99=c['p99'],whole_pass=allok,local_err=nr,local_grad=ng,local_both=passed,
       detail_pass=bool(allok and a['outside']<=c['outside'] and a['p99']<=c['p99'] and passed==len(boxes)))))
 for arm in sorted(set(x['arm']for x in g)):
  t=[x for x in g if x['arm']==arm]
  m=lambda k:median(z[k]for z in t) if t[0][k]!='' else float('nan')
  print(name,arm,len(t),'ms',*[round(m(k),2)for k in ('first','warm','last')], 'errors',*[round(m(k),6)for k in ('outside','p99','outside_p99','border')],'local',*[sum(x[k]for x in t)for k in ('local_err','local_grad','local_both')])
  if arm=='Cycles':continue
  for box in boxes:
   z=[x for x in r if x['arm']==arm and x['box']==box]
   print(box,'err',*[round(median(x[k] for x in z),6) for k in ['error','cycles_error','mean_diff']],'grad',*[round(median(x[k] for x in z),4) for k in ['grad','cycles_grad','linear_grad']], 'wins',sum(x['both'] for x in z))
 writecsv(out/(name+'-regions.csv'),r);writecsv(out/(name+'-gates.csv'),g)
 return g,r
if __name__=='__main__':
 base,target,name,out=sys.argv[1:5]
 scorebatch(Path(base),Path(target),name,Path(out),sys.argv[5:] or None)
