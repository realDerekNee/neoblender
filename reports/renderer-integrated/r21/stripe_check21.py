"""Paired camera test. No per-file differences in cap, guiding or score."""
from common21 import *
import numpy as np,tempfile,sysconfig
from delivery_large13 import memory
from seed14 import verify as verify_seeds
label,_,key,stage,*seeds=sys.argv[1:]
assert key in ('lone-monk','barcelona-pavilion','racing-car','scanlands','junk','spring','classroom','monster')
assert (w/'current').read_text().strip()==stages[stage]
assert stage=='candidate' and key in ('racing-car','scanlands')
tree=w/'src'
sys.path.insert(0,str(tree/'bench/integrated'))
sys.modules.pop('release_policy',None)
from paired_instance import check_trace,warm,layer_samples,check_pair
import equal_noise as eq
assert Path(eq.__file__).resolve().is_relative_to(tree)
out=start(label)
if key in ('classroom','monster'):
    controls=l.from_file(l.o,key)
    src=Path(controls['path'])
    if not src.is_file():src=w/'input'/key/src.name
    entry=dict(source=str(src),sha256=controls['sha256'],size=src.stat().st_size)
else:
    entry=l.read(l.old/'readme-preflight/sources.json')['junk-shop' if key=='junk' else key]
    src=l.report.parent/'.scene-library/dl'/entry['source']
assert src.stat().st_size==entry['size'] and l.digest(src)==entry['sha256']
prog=bind(stage,'instanced')
assert prog.resolve()==(tree/'target/release/examples/instanced').resolve()
assert l.digest(tree/'target/release/libnbmesh.dylib')==l.digest(bind(stage,'libnbmesh.dylib'))
meta=dict(source=entry,scene=key,owner=l.owner,tree=l.head,binary=l.digest(prog),machine=memory(l),stage=stage)
l.write(meta,out/'input.json')
seed=17431
cfg=dict(scene=src.stem,blend=str(src),height=1080,profile='scene')
env=dict(NB_MATERIAL_NODES=1,NB_PACK_IMAGES=1,NB_LARGE_ATLAS=1,NB_CLAMP_INDIRECT=1,NB_PHYSICS_REFERENCE=0,
         INTEGRATED_FOOTPRINT=1,CYCLES_METAL_SPECIALIZATION_LEVEL=0,CYCLES_METAL_DISABLE_BINARY_ARCHIVES=1)


assert key=='scanlands'
label_prior,=seeds
loc=r/'evidence'/label_prior
m=l.read(loc/'manifest.json')
assert m['rc']==0 and not l.read(r/(label_prior+'-safety.json'))['device']
assert l.read(loc/'input.json')['source']==entry
ref=l.read(loc/'ref/result.json')
part=ref['result']
info=ref['slice']
assert info['spp']==4 and info['seed']==233
dest=out/'ref'
config=dict(cfg,src=str(src),backend='cycles',cycles_control=True,rigs=False,debug=False,compositor='project',dest=str(dest),sweep='4:233:1')
cam=tree/'bench/huge/project.py'
cmd=[l.blender,'-b','--factory-startup','-Y','-t','4','--python-exit-code','1','-P',v/'seed14.py','-P',r/'narrow21.py','--',json.dumps(config)]
job=l.launch(dest,cmd,dict(env,R21_CAMERA=str(cam),R21_CAMERA_HASH=l.digest(cam)))
data,=[json.loads(x[7:]) for x in job.stdout.splitlines() if x.startswith('RESULT ')]
assert all(data[z]==part[z] for z in ['transport','version','configured','project_device'])
st=data['transport']
verify_seeds([json.loads(x.split(' ',1)[1]) for x in job.stdout.splitlines() if x.startswith('INTEGRATED_SEED_END ')],config,st)
assert st['backend']=='GPU' and not st['compositor'] and len(st['layers'])==1 and len(st['devices'])==1
width,h=st['res']
f=dest/'4-233.rgb'
assert l.digest(f)==data['rows'][0]['rgb_sha256']
orig=np.fromfile(f,dtype='<f4').reshape(h,width,3)
reg=orig[h-info['hi']:h-info['lo']].astype(float)
work=w/'tmp'
file=work/('segments-'+key)/(label_prior+'.npz')
assert l.digest(file)==part['rows'][0]['rgb_sha256']
with np.load(file,allow_pickle=False) as z:
    test=np.stack([z[st['layers'][0][0]+'.Combined.'+a] for a in 'RGB'],axis=-1).astype(float)
delta=np.abs(test-reg)
row=dict(segment=label_prior,owner=m['owner'],max=float(delta.max()),mae=float(delta.mean()),rms=float(np.linalg.norm(delta)/np.linalg.norm(reg)),ctrl=l.digest(f),part=l.digest(file))
l.write(row,out/'equivalence.json')
print(row,flush=True)
l.write(data,dest/'result.json')
retire(f)
assert row['rms']<.00001 and np.isfinite(reg).all()
assert l.eligibility()
(work/('ready-'+key)).write_text(label)
