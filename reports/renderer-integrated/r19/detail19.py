"""Build lossless audit panels from the signed-off, unscaled PNG outputs."""
from detail_gate19 import *
from PIL import Image,ImageDraw,ImageFont
import numpy as np
import shutil
assert shutil.disk_usage(root).free>4*2**30
def save(name,rows):
    with (root/name).open('w') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        wr.writeheader();wr.writerows(rows)
def font(px,bold=False):
    path=Path('/System/Library/Fonts/Supplemental')/('Arial Bold.ttf' if bold else 'Arial.ttf')
    return ImageFont.truetype(str(path),px) if path.is_file() else ImageFont.load_default(size=px)
def panel(records,head,tag,out):
    frame=Image.new('RGB',(1212,110+8*184+22),(14,23,34))
    pen=ImageDraw.Draw(frame)
    def text(x,y,value,sz,ink='#f0f5fa',b=False):pen.text((x,y),value,font=font(sz,b),fill=ink)
    text(18,13,head,24,b=True)
    text(18,46,tag,15,'#afc3d1')
    for i,col in enumerate(['Cycles 256   /   233','Cycles 256   /   9941','Cycles 32   /   timed','Neo   /   guided']):
        text(18+296*i,78,col,17,'#77d7ca' if i==3 else '#e8eff5',True)
    for j,(line,crops,stat,ok) in enumerate(records):
        y=106+j*184
        text(18,y,line,16,'#e0eef7',True)
        text(609,y,stat,16,('#7ce7cd' if ok else '#ffac8d') if ok!=None else '#b6c5cf',True)
        for i,crop in enumerate(crops):
            x=18+i*296
            if crop is None:
                pen.rectangle([x,y+26,x+287,y+169],fill='#203142')
                text(x+14,y+85,'No matching frame',16,'#a3b1c0')
            else:
                assert crop.size==(288,144)
                frame.paste(crop,(x,y+26))
    assert len(records)==8
    frame.save(out)
    with Image.open(out) as im:
        for j,(_,crops,_,_) in enumerate(records):
            for i,crop in enumerate(crops):
                if crop is None:continue
                x,y=18+i*296,132+j*184
                assert im.crop((x,y,x+288,y+144)).tobytes()==crop.tobytes()

totals=[];details=[]
def evaluate(n,key,label=None,variant=None,frame=2,role='main'):
    label=label or key
    variant=variant or key
    rule=subjects[key]
    assert sha(root.parent/rule['location_only'])==rule['sha256']
    base=root.parent/f'r{n}'/'evidence'/label
    manifest=read(base/'manifest.json')
    assert manifest['label']==label
    hashes={name:(size,h) for name,size,h in manifest['files']}
    ticket=manifest['owner']
    assert len(hashes)==len(manifest['files'])
    def validated(path):
        f=base/path
        assert hashes[str(path)]==(f.stat().st_size,sha(f)),f
        return f
    def obj(name):return read(validated(name))
    def load_image(f):
        if base in f.parents:validated(f.relative_to(base))
        with Image.open(f) as im:
            assert list(im.size)==rule['size'] and im.mode in ('RGB','RGBA'),(f,im.mode,im.size)
            return im.convert('RGB')
    meta=dict(round=n,subject=key,variant=variant,label=label,ticket=ticket)
    rows=[];chars=[];linear=[];budgets=set()
    for i,seed in enumerate(plan['seeds'],1):
        paths=[None]*4
        qfile=f'quality-{i}.json'
        ref=f'reference-{i}.json'
        png=f'cycles{i}/32-{seed}.png'
        post=f'post{i}/{frame}.png'
        if png in hashes:paths[2]=validated(png)
        if post in hashes:paths[3]=validated(post)
        if label=='scanBanded':
            # Successful untimed controls. No time, score, or failed-frame PNG from scanSafe is used.
            ref_job=root/'evidence/scanRefTiles'
            sig=read(ref_job/'manifest.json')
            assert not sig['rc'] and not manifest['rc'] and paths[2] is None
            for rel,sz,h0 in sig['files']:
                assert (ref_job/rel).stat().st_size==sz and sha(ref_job/rel)==h0
            source=read(ref_job/'input.json')
            q=obj(f'resident-{i}.json')
            assert source['source']['sha256']==q['source']['sha256'] and q['seed']==seed and q['owner']==ticket
            status=read(ref_job/'ref/result.json')['result']
            postdata=obj(f'post{i}/result.json')['result']
            assert status['version']==postdata['version']=='02f0899d78e3'
            assert all(postdata[k]==status['transport'][k] for k in ('camera','frame','view','look','exposure','gamma'))
            assert [(v['spp'],v['seed']) for v in status['rows']]==[(256,233),(256,9941)]
            assert postdata['rows'][2]['sha']==q['neo_raw']
            budgets.update(q['budgets'].values())
            paths[:2]=[ref_job/'ref'/f'256-{v}.png' for v in (233,9941)]
        if ref in hashes:
            a=obj(ref)
            folder=Path(a['path']) if a['cached'] else base/'ref'
            if key=='scanlands' and a['cached']:
                saved=root/'evidence/scanRefTiles'
                receipt=read(saved/'manifest.json')
                assert not receipt['rc'] and receipt['owner']==a['owner']
                folder=saved/'ref'
                for rel,size,digest in receipt['files']:
                    if rel.startswith('ref/'):assert (saved/rel).stat().st_size==size and sha(saved/rel)==digest
            assert a['seed']==[233,9941] and a['version']=='02f0899d78e3'
            if a['cached']:assert root.parent in folder.resolve().parents
            status=read(folder/'result.json')['result']
            assert status['version']==a['version'] and status['transport']['backend']=='GPU'
            assert [x['seed'] for x in status['rows']]==a['seed']
            assert all(x['spp']==256 for x in status['rows'])
            assert [x['rgb_sha256'] for x in status['rows']]==a['hashes']
            paths[:2]=[folder/f'256-{s}.png' for s in a['seed']]
        pair=qfile in hashes and all(x is not None for x in paths)
        if pair:
            q=obj(qfile);cy=obj(f'cycles{i}/result.json')['result'];neo=obj(f'post{i}/result.json')['result']
            assert q['owner']==ticket and q['order']==i and q['seed']==seed
            assert q['reference']==a['target'] and q['source']['sha256']==a['source']
            assert cy['version']==neo['version']==a['version']
            assert cy['transport']['backend']=='GPU' and cy['transport']['res']==rule['size']
            assert len(cy['rows'])==1 and cy['rows'][0]['seed']==seed and cy['rows'][0]['spp']==32
            assert q['cy_raw']==cy['rows'][0]['rgb_sha256']
            assert q['standard_raw' if frame==1 else 'neo_raw']==neo['rows'][frame]['sha']
            budgets.update(q['budgets'].values())
            linear.append(q['standard_ok' if frame==1 else 'quality'])
            h=[sha(f) for f in paths]
        else:assert manifest['rc'] or role=='missing',(n,key,i)
        images=[None if f is None else load_image(f) for f in paths]
        for name,x,y,w,height in rule['boxes']:
            crops=[None if im is None else im.crop((x,y,x+w,y+height)) for im in images]
            text=f'{seed}     /     {name}     /     ({x}, {y})'
            if not pair:
                chars.append((text,crops,'Unpaired     /     no score',None))
                continue
            a0,b0,c0,n0=(np.asarray(im,dtype=np.int16) for im in crops)
            def err(z):return int(np.abs(2*z-a0-b0).sum(dtype=np.int64))
            cy2,ne2=err(c0),err(n0)
            cy1,ne1=[x/(6*w*height) for x in (cy2,ne2)]
            ok=ne2<=cy2
            rows.append(dict(**meta,seed=seed,frame=frame,box=name,x=x,y=y,w=w,h=height,cy_sum2=cy2,neo_sum2=ne2,
                cy_mae=cy1,neo_mae=ne1,delta=ne1-cy1,ref1_hash=h[0],ref2_hash=h[1],cy_hash=h[2],neo_hash=h[3],
                reference=q['reference'],tree=q['tree'],**{'pass':ok}))
            chars.append((text,crops,f'Cycles {cy1:.3f}          Neo {ne1:.3f}          {ne1-cy1:+.3f}          '+('PASS' if ok else 'FAIL'),ok))
    out=root/f'detail-r{n}-{variant}.png'
    heads=f"R{n}     /     {rule['scene']}     /     {variant}     /     ticket {ticket}"
    status='REJECTED TICKET' if manifest['rc'] else 'DIAGNOSTIC' if role!='main' else 'DETAIL AUDIT'
    tags=' + '.join(map(str,sorted(budgets))) or 'unpaired'
    panel(chars,heads,f'{status}      |      Native pixels 100%      |      RGB MAE in display levels      |      Neo samples or cap  {tags}      |      2 seeds, 4 regions each',out)
    passed=sum(x['pass'] for x in rows)
    g=dict(**meta,role=role,rc=manifest['rc'],count=len(rows),passes=passed,linear=(len(linear)==2 and all(linear)),
           roi_sha=sha(spec),panel=out.name,panel_sha=sha(out))
    ok=check(g,rows)
    g.update(detail_ok=ok,eligible=not g['rc'] and g['linear'] and ok and role=='main',
        worst=max((z['delta'] for z in rows),default=''))
    totals.append(g); details.extend(rows)
    print(n,variant,'ticket',ticket,'rc',g['rc'],'pass',passed,'/',len(rows),'worst',round(g['worst'],4) if rows else '-','eligible',g['eligible'])
for n in [18,19]:
    for k in ['raceC','barcaC','loneC']:evaluate(n,k)
evaluate(18,'scanlands','scanC',role='missing')
if (root/'evidence/scanSafe/manifest.json').exists() and not read(root/'evidence/scanSafe/manifest.json')['rc']:
    evaluate(19,'scanlands','scanSafe',role='protected')
else:
    evaluate(19,'scanlands','scanBanded',role='missing')
evaluate(19,'loneC','adaptiveLone','adaptiveLone',role='diagnostic')
evaluate(19,'loneC','loneTail','standardLone',1,'diagnostic')
evaluate(19,'loneC','loneTail','tailLone',2,'diagnostic')
save('detail-boxes.csv',details)
save('detail-results.csv',totals)
results=verified()
with (root.parent/'r18/matrix.csv').open() as f:prior={z['label']:z for z in csv.DictReader(f)}
rows=[]
for k in ['raceC','barcaC','loneC']:
    g=results[18,k]; b=prior[k]
    assert b['ticket']==g['ticket'] and b['speedup'] and b['linear_ok']=='True' and g['linear']=='True'
    rows.append(dict(scene=b['name'],ticket=g['ticket'],passed=g['passes'],required=8,
                     result='upheld' if g['eligible']=='True' else 'withdrawn',
                     speedup=b['speedup'] if g['eligible']=='True' else '',panel=g['panel']))
save('r18-review.csv',rows)
