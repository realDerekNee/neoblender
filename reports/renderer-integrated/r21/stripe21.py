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

spp,seed,lo,hi=map(int,seeds)
assert len(seeds)==4 and spp in (4,256) and seed in (233,9941)
assert 0<=lo<hi<=1080
assert hi-lo<=(270 if key=='racing-car' else 90)
if spp==256:assert (w/'tmp'/('ready-'+key)).is_file()
dest=out/'ref'
sweep=f'{spp}:{seed}:1'
config=dict(cfg,src=str(src),backend='cycles',cycles_control=True,rigs=False,debug=False,compositor='project',dest=str(dest),sweep=sweep,rows21=[lo,hi])
flags=dict(env,R21_CAMERA_HASH=l.digest(tree/'bench/huge/project.py'))
cmd=[l.blender,'-b','--factory-startup','-Y','-t','4','--python-exit-code','1','-P',v/'seed14.py','-P',r/'stripe_cam21.py','--',json.dumps(config)]
p=l.launch(dest,cmd,flags)
data,=[json.loads(x[7:]) for x in p.stdout.splitlines() if x.startswith('RESULT ')]
peak,=[list(map(int,x.split()[1:])) for x in p.stderr.splitlines() if x.startswith('MEMORY_BYTES ')]
info,=[json.loads(x[6:]) for x in p.stdout.splitlines() if x.startswith('SLICE ')]
assert peak[1]<27*2**30 and peak[0]<26*2**30
st=data['transport']
verify_seeds([json.loads(x.split(' ',1)[1]) for x in p.stdout.splitlines() if x.startswith('INTEGRATED_SEED_END ')],config,st)
assert st['backend']=='GPU' and st['rt']=='ON' and len(st['devices'])==1 and 'Apple M4 Pro' in st['devices'][0]
assert data['version']=='02f0899d78e3' and data['configured']==data['project_device']
assert [info[a] for a in ['lo','hi','seed','spp']]==[lo,hi,seed,spp]
f=dest/'channels.npz'
z,=data['rows']
assert z['rgb_sha256']==l.digest(f) and (z['seed'],z['spp'])==(seed,spp)
assert l.eligibility()
l.write(dict(result=data,peak=peak,after=memory(l),slice=info),dest/'result.json')
goal=w/'tmp'/('segments-'+key)
goal.mkdir(exist_ok=True)
file=goal/(label+'.npz')
assert not file.exists()
f.rename(file)
l.log('stored',key,lo,hi,z['ms'],info['channels'])
