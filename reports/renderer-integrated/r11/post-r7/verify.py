"""R7 image and energy checks only. Do not import timings, or replace R11 receipts."""
import sys,csv,json,hashlib
from pathlib import Path
from PIL import Image
import numpy as np
z=Path(__file__).resolve().parent
o=z.parent
f=z/'scenes'
head=(z/'revision.txt').read_text().strip()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def jsonread(p):return json.loads(p.read_text())
def csvread(p):return list(csv.DictReader(p.open()))
def raw(n):return f/(n+'.f32')
def write(name,rows):
    if rows:
        with (z/name).open('w') as dest:
            w=csv.DictWriter(dest,fieldnames=rows[0].keys(),lineterminator='\n')
            w.writeheader();w.writerows(rows)
    print(name,len(rows))
def rgb(p):return np.asarray(Image.open(p).convert('RGB'),dtype=float)
def valid(name):
    p=f/(name+'.json')
    if not p.is_file():return
    x=jsonread(p)
    assert x['head']==head and all(sha(f/k)==v for k,v in x['files'].items())
    return x
def bias(name,ref):
    a=np.fromfile(raw(name),'<f4').reshape(ref.shape).astype(float)
    assert np.isfinite(a).all() and np.isfinite(ref).all()
    mean=a.mean((0,1));target=ref.mean((0,1),dtype=float)
    v=100*(mean.mean()/target.mean()-1)
    c=100*(mean/target-1)
    return dict(bias_pct=v,channel_abs_pct=abs(c).max(),red=c[0],green=c[1],blue=c[2],linear_ok=abs(v)<=2 and abs(c).max()<=3)
sys.path.insert(0,'bench/production')
from score import quality,passes_gate,independent_mse
high=[]
comparisons=[]
for s in ('classroom','monster'):
    x=valid(s)
    if not x:continue
    b=Path('target/production')/s/'int11'
    meta=jsonread(b/'cycles_512r.json')
    a,b1=[np.asarray(Image.open(b/f'cycles_512r.{k}.png').convert('RGB'),np.float32) for k in 'ab']
    img=Image.open(f/(s+'.png'))
    parts=Path('.integrate/r11-cross')/s
    reference=Image.open(b/'cycles_512r.png')
    cy=Image.open(b/'cycles_32.png')
    trial='neo_'+str(x['job']['spp'])
    sources=dict(local=reference)
    for i,t in enumerate('AB'):
        sources['check_'+t]=Image.open(parts/f'cycles-2816-{t}.png')
        sources['combined_'+t]=Image.fromarray(np.load(parts/f'all-{i}.npy'))
    checks=[]
    for label,ref in sources.items():
        val=quality(img,ref);gate=quality(cy,ref)
        checks.append(passes_gate(val,gate))
        comparisons.append(dict(scene=s,reference=label,psnr=val[0],ssim=val[1],detail=val[2],gate_db=gate[0],gate_ssim=gate[1],gate_detail=gate[2],pass_display=checks[-1]))
    mse=independent_mse(img,a,b1);cymse=independent_mse(cy,a,b1)
    q=quality(img,reference)
    ref=np.zeros((meta['height'],meta['width'],3))
    for k in range(meta['parts']):
        ref+=np.fromfile(b/f'cycles_512r.{k}.linear','<f8').reshape(*ref.shape[:2],4)[::-1,:,:3]/meta['chunks']
    previous=[v for v in csvread(o/'production.csv') if v['scene']==s and v['trial']==trial]
    high.append(dict(scene=s,trial=trial,psnr=q[0],ssim=q[1],detail=q[2],split_mse=mse,cycles_split=cymse,outliers='',
        old_psnr=previous[0]['psnr'] if previous else '',display_ok=all(checks) and 0<mse<=cymse,**bias(s,ref)))
write('real-all.csv',comparisons)
sys.path.insert(0,'bench/core')
sys.argv=['verify.py',str(o.parents[1]/'core')]
sys.modules.pop('score')
from product_score import Ref
scene='perfume_glass'
source=o/'references'/scene
ref=Ref(source/'common.png')
cy=ref.measure(jsonread(o/'stills'/f'{scene}-cycles/result.json')['row']['png'])
for seed in (365,2027,7919):
    name=f'perfume-{seed}'
    x=valid(name)
    if not x:continue
    q=ref.measure(f/name/f'{scene}_640spp.png')
    old=ref.measure(jsonread(o/'stills'/f'{scene}-fixed640-{seed}/result.json')['row']['png'])
    ok=all(q[k]>=cy[k] for k in ('psnr','ssim','edge_db')) and q['outliers']<=cy['outliers']
    high.append(dict(scene=scene,trial=name,psnr=q['psnr'],ssim=q['ssim'],detail=q['edge_db'],split_mse='',cycles_split='',outliers=q['outliers'],
        old_psnr=old['psnr'],display_ok=ok,**bias(name,np.load(source/'common.npy'))))
write('high.csv',high)
low=[];paired=[]
for s in ('phone_dark','speaker_light','film','water','volume'):
    l=valid(s+'-prior');r=valid(s+'-port')
    if not l or not r:continue
    assert l['renderer']==(o/'revision.txt').read_text().strip() and r['renderer']==head
    for k in ('flags','input','spp'):assert l[k]==r[k]
    pl,pr=[[f/y for y in x['files'] if y.endswith('.png')] for x in (l,r)]
    assert len(pl)==len(pr)>0
    ctrl=f/(s+'-check.json')
    obs=jsonread(ctrl) if ctrl.exists() else None
    if obs:
        assert len(obs['images'])==len(pl) and obs['spp']==256 and obs['source']==jsonread(o/'saved-controls.json')[s]['sha256']
    for idx,(u,v) in enumerate(zip(pl,pr)):
        a,b=rgb(u),rgb(v)
        dims=(720,1280,3) if s in ('phone_dark','speaker_light') else (360,640,3)
        assert a.shape==b.shape==dims and u.name==v.name
        if obs:
            receipt=obs['images'][idx];t=f/receipt['path']
            assert sha(t)==receipt['sha256'] and receipt['mode']['device']=='GPU'
            if s=='film':assert u.stem.endswith('f%03d'%receipt['mode']['frame'])
            q0,q1=[quality(Image.open(w),Image.open(t)) for w in (u,v)]
            paired.append(dict(scene=s,file=u.name,reference=t.name,prior_db=q0[0],port_db=q1[0],delta_db=q1[0]-q0[0],
                prior_ssim=q0[1],port_ssim=q1[1],delta_ssim=q1[1]-q0[1],prior_detail=q0[2],port_detail=q1[2],delta_detail=q1[2]-q0[2]))
        d=b-a
        low.append(dict(scene=s,file=u.name,spp=l['spp'],old_std=a.std(),new_std=b.std(),delta_mae=np.abs(d).mean(),delta_max=abs(d).max(),
            psnr_change=-10*np.log10(max(1e-16,(d**2).mean()/255**2)),above24=(abs(d).max(axis=2)>24).sum()))
write('low.csv',low)
write('paired.csv',paired)
checks=[]
for cfg in ('cpu-product','cpu-physics','metal-product','metal-physics'):
    for group,n in [('common',45),('needle',6)]:
        path=z/f'{cfg}-{group}.csv'
        if not path.exists():continue
        items=csvread(path)
        assert len({i['check'] for i in items})==len(items)==n
        furnace={v['check']:v['value'] for v in items}
        checks.append(dict(mode=cfg,group=group,n=n,passed=sum(i['passed']=='True' for i in items),**{k:furnace.get(k,'') for k in ['roughglass','metal','grazing','coat']}))
write('gates.csv',checks)
