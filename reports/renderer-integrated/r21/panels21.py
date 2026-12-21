"""Create and re-read unscaled display evidence. Every ROI is registered before the first ticket."""
from pathlib import Path
import csv,hashlib,json,sys,math
import numpy as np
from PIL import Image,ImageDraw,ImageFont
r=Path(__file__).resolve().parent
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_bytes())
A=load(r/'windows21.json')
B=load(r/'regions21.json')
E=load(r/'extra21.json')
D=load(r/'scan-windows21.json')
assert sha(r/'windows21.json')=='2bfc2c81ac504b3dccd69b5099fc0196d3427f1d8a8a64b85359dd20c8233f0e'
assert sha(r/'regions21.json')==E['base']=='d465a6fa52d802094d5d675d25e2bb3f5fe558b6e3a679ae0fa765744a348ac6'
assert sha(r/'scan-windows21.json')=='953a32e752004239396fc95aae1993f47a43b0eb52c990e6e88dacf8f343be6b'
active={'racing-car':'raceC','barcelona-pavilion':'barcaC','lone-monk':'loneC','scanlands':'scanlands'}
def windows(scene):
    z=B['scenes'][scene]
    crop=[]
    if scene in active:
        spec=A['rois'][active[scene]]
        assert spec['size']==z['res']
        crop+=[('integrated','MAE',*item) for item in spec['boxes']]
    crop+=[('four','RMSE',*item,B['width'],B['height']) for item in z['boxes']+[E['scenes'][z['source']]['box']]]
    if scene=='scanlands':
        assert D['source_sha256']==z['source']
        crop+=[('studio','both',*item) for item in D['windows']]
    for track,metric,name,x,y,w,h in crop:assert 0<=x<=z['res'][0]-w and 0<=y<=z['res'][1]-h
    return crop
def font(size,bold=False):
    p=Path('/System/Library/Fonts/Supplemental')/('Arial Bold.ttf' if bold else 'Arial.ttf')
    return ImageFont.truetype(str(p),size) if p.is_file() else ImageFont.load_default(size=size)
def gradient(ref,cy,neo):
    # Signed RGB dot products on shared horizontal and vertical edges, no wrap.
    assert ref.shape==cy.shape==neo.shape and ref.ndim==3 and ref.shape[-1]==3
    a,b,c=[np.asarray(x,dtype=np.int64) for x in [ref,cy,neo]]
    def dot(u,v):
        return sum(int(np.sum(np.diff(u,axis=k)*np.diff(v,axis=k),dtype=np.int64)) for k in (0,1))
    den,x,y=dot(a,a),dot(a,b),dot(a,c)
    return dict(grad_energy=den,grad_dot_c=x,grad_dot_n=y,grad_c=x/den if den else None,
                grad_n=y/den if den else None,grad_ok=den>0 and 10*y>=9*den)
def metric(ref,cy,neo,gate):
    g=gradient(ref,cy,neo)
    v=[(a.astype(np.int32)-ref.astype(np.int32)) for a in (cy,neo)]
    a,b=[int(np.abs(x).sum(dtype=np.int64)) for x in v]
    u,w=[int(np.square(x).sum(dtype=np.int64)) for x in v]
    n=ref.size
    ok=dict(MAE=b<=a,RMSE=w<=u,both=b<=a and w<=u)[gate]
    return dict(abs_c=a,abs_n=b,sq_c=u,sq_n=w,mae_c=a/n,mae_n=b/n,rmse_c=math.sqrt(u/n),rmse_n=math.sqrt(w/n),error_ok=ok,**g,passed=ok and g['grad_ok'])
def table(p,data):
    with p.open('w') as f:
        c=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n')
        c.writeheader();c.writerows(data)
def make(label):
    folder=r/'evidence'/label
    m=load(folder/'manifest.json')
    hashes={f:h for f,s,h in m['files']}
    inp=load(folder/'input.json')
    scene=inp['scene']
    z=B['scenes'][scene]
    assert z['source']==inp['source']['sha256']
    crop=windows(scene)
    def read(path):
        assert sha(folder/path)==hashes[path]
        obj=Image.open(folder/path).convert('RGB')
        assert list(obj.size)==z['res']
        return obj
    refs=load(folder/'reference-1.json')
    disp=load(folder/'display.json')
    assert disp['linear_sha256']==refs['target'] and disp['png_sha256']==hashes['mean.png'] and disp['control_max']==0
    ref=read('mean.png')
    width=1228
    height=88+2*sum(h+41 for track,gate,n,x,y,w,h in crop)
    paper=Image.new('RGB',(width,height),'#101820')
    draw=ImageDraw.Draw(paper)
    def text(x,y,msg,size=14,tint='#e4eff5',bold=False):draw.text((x,y),msg,font=font(size,bold),fill=tint)
    text(18,12,f"{scene}    /    {label}    /    {inp['tree'][:8]}    /    FIFO {m['owner']}    /    1:1 pixels    /    Neo edge minimum 90%",19,bold=True)
    for i,msg in enumerate(['Cycles mean 2 x 256','Cycles 32','Neo (timed)','|Neo - reference| x 4']):
        text(18+i*302,47,msg,16,'#8ce5d0',True)
    top=76;rows=[]
    for ix,seed in enumerate(A['seeds'],1):
        f=folder/f'quality-{ix}.json'
        if not f.is_file():
            assert m['rc']!=0
            text(18,top+15,f'Seed {seed}: missing pair. Entire ticket excluded.',17,'#ff9e8b',True)
            break
        rec=load(f)
        assert rec['reference']==refs['target'] and rec['seed']==seed and rec['owner']==m['owner'] and rec['tree']==inp['tree']
        if ix>1:assert load(folder/f'reference-{ix}.json')==refs
        cy=read(f'cycles{ix}/32-{seed}.png');neo=read(f'post{ix}/2.png')
        for index,(track,gate,name,x,y,w,h) in enumerate(crop,1):
            box=(x,y,x+w,y+h)
            src=[np.asarray(i.crop(box)) for i in (ref,cy,neo)]
            v=metric(*src,gate)
            ok=v['passed']
            accent='#8ce5d0' if ok else '#ffa78c'
            text(18,top,f"{seed}    {track} {index}    ({x}, {y})    {w} x {h}    {gate} "+('PASS' if v['error_ok'] else 'FAIL')+"    Edge "+('PASS' if v['grad_ok'] else 'FAIL')+"    Overall "+('PASS' if ok else 'FAIL')+
                 f"      Cycles / Neo    MAE  {v['mae_c']:.3f} / {v['mae_n']:.3f}       RMSE  {v['rmse_c']:.3f} / {v['rmse_n']:.3f}    "+(f"Edge  {v['grad_c']:.1%} / {v['grad_n']:.1%}" if v['grad_energy'] else "Edge  n/a"),14,accent,True)
            residual=np.minimum(255,4*np.abs(src[0].astype(np.int16)-src[2])).astype(np.uint8)
            for col,pixels in enumerate(src+[residual]):paper.paste(Image.fromarray(pixels),(18+col*302,top+22))
            rows.append(dict(ticket=label,scene=scene,owner=m['owner'],tree=inp['tree'],seed=seed,index=index,track=track,name=name,gate=gate,x=x,y=y,w=w,h=h,top=top+22,**v))
            top+=h+41
    dest=r/f'detail-{label}.png'
    paper.crop((0,0,width,min(height,top+54))).save(dest,compress_level=4)
    assert rows
    table(r/f'detail-{label}.csv',rows)
    complete=not m['rc'] and len(rows)==len(crop)*2
    z=dict(label=label,scene=scene,ref=refs['target'],source=refs['source'],tree=inp['tree'],owner=m['owner'],error_pass=sum(v['error_ok'] for v in rows),gradient_pass=sum(v['grad_ok'] for v in rows),local_pass=sum(v['passed'] for v in rows),expected=2*len(crop),count=len(rows),complete=complete,gate=bool(complete and all(v['passed'] for v in rows)),png=sha(dest),data=sha(dest.with_suffix('.csv')))
    if scene=='scanlands':z['studio_reference_same']=refs['target']==D['reference']['linear_mean_sha256']
    print(label,z['local_pass'],z['expected'],z['gate'])
    dest.with_suffix('.json').write_text(json.dumps(z,indent=2)+'\n')
def verify(label):
    path=r/f'detail-{label}.png'; image=Image.open(path).convert('RGB')
    z=load(path.with_suffix('.json'))
    assert sha(path)==z['png'] and sha(path.with_suffix('.csv'))==z['data']
    crops=windows(z['scene'])
    rows=list(csv.DictReader(path.with_suffix('.csv').open()))
    assert len(rows)==z['count']
    good=0
    for i,row in enumerate(rows):
        track,g,n,x,y,w,h=crops[i%len(crops)]
        assert int(row['seed'])==A['seeds'][i//len(crops)] and n==row['name']
        assert (x,y,w,h)==tuple(int(row[k]) for k in ('x','y','w','h'))
        yy=int(row['top'])
        triple=[np.asarray(image.crop((xx,yy,xx+w,yy+h))) for xx in [18,320,622]]
        values=metric(*triple,g)
        assert all(('' if v is None else str(v))==row[k] for k,v in values.items())
        good+=values['passed']
    assert good==z['local_pass'] and z['gate']==(z['complete'] and good==len(crops)*2)
if __name__=='__main__':
    for name in sys.argv[1:]:
        if name=='check':
            for path in r.glob('detail-*.png'):verify(path.stem[7:])
        else:make(name);verify(name)
    if len(sys.argv)==1:print({s:len(windows(s)) for s in active})
