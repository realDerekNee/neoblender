"""Generate a native-pixel diagnostic chart. Each pixel is shown twice per axis with no interpolation."""
from pathlib import Path
import csv,json,hashlib,shutil
r=Path(__file__).resolve().parent
def read(f):return json.loads(f.read_text())
def write(d,f):f.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def table(rows,f):
    with f.open('w') as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
q={'perfumeC':read(r/'evidence/perfumeC/manifest.json')}
assert q['perfumeC']['rc']==0 and shutil.disk_usage(r).free>4*2**30
good={q['perfumeC']['owner']:'perfumeC'}

from PIL import Image,ImageDraw,ImageFont
import numpy as np,shutil
assert shutil.disk_usage(r).free>730*2**20
ref=r.parent/'r11/references/perfume_glass'
ticket=q['perfumeC']
refdata=read(ref/'receipt.json')
assert sha(ref/'common.png')==refdata['png']
label='perfumeC'
sources=[('Reference (8192)',ref/'common.png')]
bounds={'inside':(619,393,678,462),'edge':(710,304,775,475),'reflection':(495,525,785,720)}
rows=[]
for name in ['cycles','bounded-320-365','bounded-320-2027','bounded-320-7919']:
    folder=r/'evidence'/label/'batch'/name
    if not (folder/'audit.json').exists():continue
    z=read(folder/'record.json')
    a=read(folder/'audit.json')
    assert z['owner']==ticket['owner'] and z['reference']==refdata['linear']
    src=folder/Path(z['row']['png']).name
    assert sha(src)==z['display']
    title='Cycles (512)' if name=='cycles' else 'Neo '+str(z['seed'])
    sources.append((title,src))
    for key,b in bounds.items():
        region=a[key]
        assert list(b)==region['bounds']
        rows.append(dict(name=title,region=key,linear_bias_pct=region['bias'],linear_rmse=region['rmse'],
                 display_mae=region['mae'],input_sha=z['display'],ticket_exit=ticket['rc']))
if rows:table(rows,r/'perfume-regions.csv')
if len(sources)<3:raise SystemExit('No pair for visual review')
for key,box in bounds.items():
    x,y,x1,y1=box
    extent=((x1-x)*2,(y1-y)*2)
    columns=2 if key=='reflection' else len(sources)
    step=max(extent[0],151)+10
    dy=extent[1]+37
    result=Image.new('RGB',(step*columns+8,dy*((len(sources)+columns-1)//columns)+10),(25,27,33))
    draw=ImageDraw.Draw(result)
    font=ImageFont.load_default(size=15)
    for i,(title,src) in enumerate(sources):
        left=8+step*(i%columns)
        top=6+dy*(i//columns)
        draw.text((left,top),title,font=font,fill=(251,251,251))
        with Image.open(src) as frame:
            assert frame.size==(1280,720)
            tile=frame.convert('RGB').crop(box)
            zoom=tile.resize(extent,Image.Resampling.NEAREST)
            assert np.array_equal(np.repeat(np.repeat(np.array(tile),2,axis=0),2,axis=1),np.array(zoom))
            result.paste(zoom,(left,top+27))
    result.save(r/('perfume-'+key+'.png'))
print(len(sources),'sources','exit',ticket['rc'])

# Use the same complete inspection window as the earlier blinded comparisons.
assert ticket['rc']==0 and good[ticket['owner']]==label and len(sources)==5
def frame(path):
    with Image.open(path) as pic:
        return np.asarray(pic.convert('RGB'))[224:720,490:790]
pair_evidence={}
for title, path in sources[2:]:
    seed=title.split()[-1]
    target=r/('perfume-pair-'+seed+'.png')
    expected=np.hstack([frame(sources[1][1]),frame(path)]).repeat(2,0).repeat(2,1)
    Image.fromarray(expected).save(target)
    with Image.open(target) as pic:
        assert np.array_equal(np.asarray(pic),expected)
    pair_evidence[seed]=dict(sha=sha(target),left=sha(sources[1][1]),right=sha(path))
write(dict(label=label,owner=ticket['owner'],ref=refdata['png'],scale=2,bounds=[490,224,790,720],
           pairs=pair_evidence),r/'perfume-window.json')
