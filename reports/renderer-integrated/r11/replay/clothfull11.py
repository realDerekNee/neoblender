"""Fresh full film with a 131072-path submission ceiling. Do not start the failed window variant."""
from pathlib import Path
import os,sys,json,time,subprocess as sp,shutil,hashlib,csv
import numpy as np
sys.path[:0]=['bench/integrated','bench/production']
from locked import locked,LOCK,REPORT,ROOT
from stills import digest
from compare_probes import buffers
assert LOCK.read_text().strip()==os.environ['INTEGRATED_LOCK_OWNER']
o=REPORT/'integrated/r11'
phase=sys.argv[1]
assert phase in ('primary','r7')
d=o if phase=='primary' else o/'post-r7'
exe=ROOT/('target/intbin11r7' if phase=='r7' else 'target/intbin11')/'production'
f=d/'cloth'
f.mkdir(exist_ok=True,parents=True)
assert (d/'revision.txt').read_text().strip()==sp.check_output(['git','rev-parse','HEAD'],text=True).strip()
b=ROOT/'target/production/flat/int11'
src=ROOT/'target/scenes/flat-archiviz.blend'
assert digest(src)==(o/'cloth/source.sha256').read_text().split()[0]
c=ROOT/'.integrate/r11-cross/cloth'
x,y,w,h=536,384,944,328
tags=['cycles_probe32','full_'+phase+'_probe32']
job=dict(chunks=1,height=1080,name='flat',spp=32,ref=True,runs=2,seed=42,part=0,parts=1,out=str(b),tag=tags[1],
         profile='scene',smooth_falloff=True,sun_sampling='split',light_sampling='portal-diffuse',probe=True,no_walk=False,tree='scene',diffuse=None)
env=dict(os.environ,NB_DUMP_AOV=str(b/'probe'),NB_CORE_BANDS='small',NB_CORE_PACED='1',NB_RENDER_CORE='1',NB_PHYSICS_REFERENCE='0',
         NB_CLAMP_INDIRECT='1',NB_FILTER_GLOSSY='1',NB_ADAPTIVE='0',NB_STILL_GLOBAL_LIGHTS='portal-diffuse',RAYON_NUM_THREADS='5')
assert not (f/'full.log').exists()
r=locked([exe,json.dumps(job)],env=env,text=True,capture_output=True)
(f/'full.log').write_text(r.stderr+'\n'+r.stdout)
r.check_returncode()
row,=[json.loads(l[7:]) for l in r.stdout.splitlines() if l.startswith('RESULT ')]
(b/(tags[1]+'.json')).write_text(json.dumps(dict(job,**row,band_policy='small',paced=True,head=(d/'revision.txt').read_text().strip()),indent=2))
images=[]
checks={}
for i,tag in enumerate(tags):
    meta=json.loads((b/(tag+'.json')).read_text())
    shutil.copy2(b/(tag+'.json'),f)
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
        assert vals.shape==(1080,1767,3)
        vals=vals[y:y+h,x:x+w]
        assert vals.shape==(h,w,3) and np.isfinite(vals).all()
        samples.append(vals.astype('d'))
    images.append(np.stack(samples))
for path in [c/'flat.json',c/'flat-mat.npy',src,exe]:checks[path.name]=digest(path)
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
