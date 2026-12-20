"""R6 dielectric hemi-side probe plus fresh no-denoise Italian Flat crop, original production masks."""
import os,sys,time,json,hashlib,subprocess as sp,csv,shutil
from pathlib import Path
import numpy as np
sys.path[:0]=['bench/integrated','bench/production']
from locked import locked,LOCK,REPORT,ROOT
from stills import digest
from compare_probes import buffers
import cloth_side_probe as quad
o=REPORT/'integrated/r11'
f=o/'cloth'
b=ROOT/'target/production/flat/int11'
c=ROOT/'.integrate/r11-cross/cloth'
src=ROOT/'target/scenes/flat-archiviz.blend'
assert digest(src)==(f/'source.sha256').read_text().split()[0]
assert LOCK.read_text().strip()==os.environ['INTEGRATED_LOCK_OWNER']
def call(args,label,env=os.environ):
    print(time.ctime(),label)
    with (f/(label+'.log')).open('x') as log:
        sp.run(args,stdout=log,stderr=sp.STDOUT,check=True,env=env)
if not (f/'quad.json').exists():
    folder=f/'quad'
    quad.scene(folder)
    job=dict(out=str(folder),height=96,name='cloth',ref=True,probe=True,runs=1,spp=8,seed=42,tag='cloth',profile='scene')
    env=dict(os.environ,NB_DUMP_AOV=str(folder/'probe'),NB_RENDER_CORE='1',NB_CLAMP_INDIRECT='0',NB_FILTER_GLOSSY='0',NB_ADAPTIVE='0')
    r=locked([ROOT/'target/intbin/production',json.dumps(job)],env=env,text=True,capture_output=True)
    (f/'quad.log').write_text(r.stderr+'\n'+r.stdout)
    r.check_returncode()
    row,=[json.loads(l[7:]) for l in r.stdout.splitlines() if l.startswith('RESULT ')]
    assert row['device']=='metal' and row['denoiser']=='none'
    assert quad.check(folder)
    x=buffers(folder/'cloth-0.aov')[0]
    (f/'quad.json').write_text(json.dumps(dict(device=row['device'],lit=float(x[20:76,10:39].mean(dtype='d')),masked=float(x[20:76,57:86].mean(dtype='d')),raw=digest(folder/'cloth-0.aov')),indent=2))
def prod(mode,*args):
    opts=[sys.executable,'bench/integrated/locked.py','production',mode,'flat','--height','1080','--round','int11','--profile','scene']
    call([*opts,*args],mode,dict(os.environ,NB_PHYSICS_REFERENCE='0',NB_RENDER_CORE='1',RAYON_NUM_THREADS='5',NB_STILL_GLOBAL_LIGHTS='portal-diffuse'))
x,y,w,h=536,384,944,328
tags=['cycles_probe32','crop_536-384-944-328_neo_probe32']
if not (b/'capture_scene.json').exists():prod('capture')
if not (b/(tags[0]+'.json')).exists():prod('cycles','--probe','--passes','32','--seed','42')
if not (b/(tags[1]+'.json')).exists():prod('neo','--probe','--passes','32','--seed','42','--region',*map(str,[x,y,w,h]))
images=[]
checks={}
for i,tag in enumerate(tags):
    meta=json.loads((b/(tag+'.json')).read_text())
    for ext in ['.json','.log']:shutil.copy2(b/(tag+ext),f)
    assert meta['seeds']==[42,83] and meta['spp']==32 and meta['probe'] and meta['ref']
    assert meta['profile']==meta['applied_profile']=='scene' and meta['controls']==meta['source_controls']==[5,10,1]
    assert ('Apple M4 Pro' in str(meta['device']) and not meta['denoise']) if i==0 else (meta['device']=='metal' and meta['denoiser']=='none')
    if not i:before=meta
    assert meta['path_limits']==before['path_limits'] and abs(meta['exposure']-before['exposure'])<1e-6
    samples=[]
    for k in range(2):
        path=b/f'{tag}-{k}.aov'
        checks[path.name]=digest(path)
        vals=buffers(path)[0]
        if not i:
            assert vals.shape==(1080,1767,3)
            vals=vals[y:y+h,x:x+w]
        assert vals.shape==(h,w,3) and np.isfinite(vals).all()
        samples.append(vals.astype('d'))
    images.append(np.stack(samples))
for path in [c/'flat.json',c/'flat-mat.npy',src,ROOT/'target/intbin/production']:checks[path.name]=digest(path)
m=np.load(c/'flat-mat.npy')[y:y+h,x:x+w]
names=json.loads((c/'flat.json').read_text())
rows=[]
for name,count in [('Velvet',51860),('Fabric',14410),('Red Leather',15432),('Fabric_Sofa',60922)]:
    keep=m==names.index(name)
    assert keep.sum()==count
    cy,neo=[im[:,keep,:].mean(axis=(1,2)) for im in images]
    q=(neo/cy-1)*100
    rows.append(dict(material=name,pixels=count,cycles=cy.mean(),integrated=neo.mean(),bias_pct=(neo.mean()/cy.mean()-1)*100,seed42_pct=q[0],seed83_pct=q[1]))
(f/'digests.json').write_text(json.dumps(checks,indent=2))
with (f/'results.csv').open('x') as file:
    wri=csv.DictWriter(file,fieldnames=rows[0]);wri.writeheader();wri.writerows(rows)
print(rows)
