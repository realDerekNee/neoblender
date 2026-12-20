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
from scipy.ndimage import uniform_filter
mask=np.load(c/'flat-mat.npy')[y:y+h,x:x+w]
names=json.loads((c/'flat.json').read_text())
base=json.loads((b/'cycles_probe32.json').read_text())
assert base['spp']==32 and base['seeds']==[42,83] and not base['denoise']
assert base['controls']==[5,10,1] and base['path_limits']==[12,8,6,12,0,24]
cy=np.stack([buffers(b/f'cycles_probe32-{i}.aov')[0][y:y+h,x:x+w,:] for i in range(2)])
size=80
rows=[]
for name in ('Velvet','Fabric','Red Leather','Fabric_Sofa'):
    if time.time()-LOCK.stat().st_mtime>470:break
    keep=mask==names.index(name)
    # Select geometry alone, before looking at either beauty image.
    a=np.pad(keep.astype('i4').cumsum(0).cumsum(1),((1,0),(1,0)))
    counts=a[size:,size:]-a[:-size,size:]-a[size:,:-size]+a[:-size,:-size]
    yy,xx=map(int,np.unravel_index(counts.argmax(),counts.shape))
    roi=(slice(yy,yy+size),slice(xx,xx+size))
    selected=keep[roi]
    tag='micro7_'+name.replace(' ','_')
    region=[x+xx,y+yy,size,size]
    print(name,region,selected.sum(),flush=True)
    job=dict(chunks=1,height=1080,name='flat',spp=32,ref=True,runs=2,seed=42,part=0,parts=1,out=str(b),tag=tag,
             profile='scene',smooth_falloff=True,sun_sampling='split',light_sampling='portal-diffuse',probe=True,no_walk=False,region=region,tree='scene',diffuse=None)
    env=dict(os.environ,NB_DUMP_AOV=str(b/'probe'),NB_RENDER_CORE='1',NB_PHYSICS_REFERENCE='0',
             NB_CLAMP_INDIRECT='1',NB_FILTER_GLOSSY='1',NB_ADAPTIVE='0',NB_STILL_GLOBAL_LIGHTS='portal-diffuse',RAYON_NUM_THREADS='5')
    log=f/(tag+'.log');assert not log.exists()
    r=locked([exe,json.dumps(job)],env=env,text=True,capture_output=True)
    log.write_text(r.stderr+'\n'+r.stdout)
    if r.returncode:raise SystemExit(r.returncode)
    record,=[json.loads(line[7:]) for line in r.stdout.splitlines() if line.startswith('RESULT ')]
    assert record['seeds']==[42,83] and record['device']=='metal' and record['denoiser']=='none'
    assert record['controls']==record['source_controls']==base['controls']
    assert record['path_limits']==base['path_limits'] and record['applied_profile']=='scene'
    samples=[b/f'{tag}-{j}.aov' for j in range(2)]
    aov=np.stack([buffers(p)[0] for p in samples])
    assert aov.shape==(2,size,size,3) and np.isfinite(aov).all()
    target=cy[(slice(None),*roi)][:,selected,:].mean(axis=(1,2),dtype=np.float64)
    obs=aov[:,selected,:].mean(axis=(1,2),dtype=np.float64)
    (f/(tag+'.json')).write_text(json.dumps(dict(job=job,record=record,head=(d/'revision.txt').read_text().strip(),
       sha=[digest(k) for k in samples+[exe,src,c/'flat-mat.npy',b/'cycles_probe32-0.aov',b/'cycles_probe32-1.aov']]),indent=2))
    rows.append(dict(material=name,x=region[0],y=region[1],w=size,h=size,pixels=int(selected.sum()),cycles=target.mean(),integrated=obs.mean(),bias_pct=(obs.mean()/target.mean()-1)*100,
        seed42_pct=(obs[0]/target[0]-1)*100,seed83_pct=(obs[1]/target[1]-1)*100))
    with (f/'micro.csv').open('w') as out:
        wri=csv.DictWriter(out,fieldnames=rows[0]);wri.writeheader();wri.writerows(rows)
