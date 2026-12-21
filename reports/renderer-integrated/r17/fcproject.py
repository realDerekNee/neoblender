"""R17. Diagnostic production fallback for unsupported instance exports only.
Only immutable linear reference streams may be reused across rounds.
"""
from common17 import *
import numpy as np,tempfile,sysconfig
from delivery_large13 import memory
from seed14 import verify as verify_seeds
from scene_profile import require_saved
import subprocess as sp
label,_,key,failure,*names=sys.argv[1:]
assert key in ('classroom','monster') and names==['split'] and label in ('splitClass','splitMonster')
raise SystemExit('Archived after ImpactingInteractivity on R1 reverse-order production. Do not replay.')
switched=True
if switched:
    from r1common import space,split_pick as pick
    space()
    for stg in ('speedR1','speedFc'):
        stages[stg]=l.read(r/'builds'/(stg+'.json'))['tree']
stage='aux'
failure_log=(r/failure/'capture0/run.log').read_text()
assert ('node_graph.Unsupported: nested bump' in failure_log or 'ValueError: linked light ' in failure_log)
assert l.read(r/failure/'input.json')['scene']==key
assert (r/failure/'post').exists() is False
assert key in ('lone-monk','barcelona-pavilion','racing-car','scanlands','junk','spring','classroom','monster')
assert stage=='aux' and (w/'current').read_text().strip()==stages[stage]
tree=w/'src'
sys.path.insert(0,str(tree/'bench/integrated'))
sys.modules.pop('release_policy',None)
from paired_instance import check_trace,warm,layer_samples
import equal_noise as eq
assert Path(eq.__file__).resolve().is_relative_to(tree)
start(label)
out=r/label
if switched:
    out=out/"switch"
    out.mkdir()
if key in ('classroom','monster'):
    controls=l.from_file(l.o,key)
    src=Path(controls['path'])
    entry=dict(source=str(src),sha256=controls['sha256'],size=src.stat().st_size)
else:
    entry=l.read(l.old/'readme-preflight/sources.json')['junk-shop' if key=='junk' else key]
    src=l.report.parent/'.scene-library/dl'/entry['source']
assert src.stat().st_size==entry['size'] and l.digest(src)==entry['sha256']
prog=bind(stage,'production')
assert prog.resolve()==(tree/'target/release/examples/production').resolve()
assert l.digest(tree/'target/release/libnbmesh.dylib')==l.digest(bind(stage,'libnbmesh.dylib'))
meta=dict(source=entry,scene=key,owner=l.owner,tree=l.head,binary=l.digest(prog),machine=memory(l),stage=stage)
l.write(meta,out/'input.json')
seed=17431
cfg=dict(scene=src.stem,blend=str(src),height=1080,profile='scene')
env=dict(NB_MATERIAL_NODES=1,NB_PACK_IMAGES=1,NB_LARGE_ATLAS=1,NB_CLAMP_INDIRECT=1,NB_PHYSICS_REFERENCE=0,
         INTEGRATED_FOOTPRINT=1,CYCLES_METAL_SPECIALIZATION_LEVEL=0,CYCLES_METAL_DISABLE_BINARY_ARCHIVES=1)
def run(task,script,config,hook=None):
    folder=out/task
    flags=dict(env)
    if task=='post':flags.update(R17_OWN_INSTANCED=str(prog))
    args=[l.blender,'-b','--factory-startup','-Y','-t','4','--python-exit-code','1']
    if hook:args+=['-P',hook]
    cmd=args+['-P',tree/'bench/huge'/script,'--',json.dumps(config)]
    p=l.launch(folder,cmd,flags)
    d,=[json.loads(x[7:]) for x in p.stdout.splitlines() if x.startswith('RESULT ')]
    peak,=[list(map(int,x.split()[1:])) for x in p.stderr.splitlines() if x.startswith('MEMORY_BYTES ')]
    assert peak[1]<27*2**30 and peak[0]<26*2**30
    l.write(dict(result=d,peak=peak,after=memory(l)),folder/'result.json')
    if script=='project.py':
        verify_seeds([json.loads(x.split(' ',1)[1]) for x in p.stdout.splitlines() if x.startswith('INTEGRATED_SEED_END ')],config,d['transport'])
    return d
def cycles(task,sweep,dest):
    job=dict(cfg,src=str(src),backend='cycles',rigs=False,debug=False,compositor='project',dest=str(dest),sweep=sweep)
    data=run(task,'project.py',job,v/'seed14.py')
    st=data['transport']
    assert st['backend']=='GPU' and st['rt']=='ON' and len(st['devices'])==1 and 'Apple M4 Pro' in st['devices'][0]
    assert data['version']=='02f0899d78e3' and data['persistent'] and data['configured']==data['project_device']
    for z in data['rows']:
        assert min(z['ms'])>0 and z['rgb_sha256']==l.digest(dest/f"{z['spp']}-{z['seed']}.rgb")
    return data
def cached_reference(control):
    folder=r.parent/'r14/final2/final'
    old=folder/'huge'/key
    if not (old/'ref/result.json').exists():return
    receipt=l.read(folder/('lease-'+key+'.json'))
    q=l.read(old/'ref/result.json')['result']
    assert receipt['exclusive'] and receipt['scene']==key
    own=receipt['owner']
    check=(old/'ref/run.log').read_text()
    assert ' lock '+own+' ' in check and ' end '+own+' 0' in check
    assert not any(e in check for e in ('DISCARD','kIOGPU','Metal retry','CPU fallback','GPU Hang'))
    assert l.read(old/'input.json')['source']['sha256']==entry['sha256']
    if any(q[k]!=control[k] for k in ('transport','version','configured','project_device')):return
    if not all((old/'ref'/f'256-{i}.rgb').is_file() for i in (233,9941)):return
    return q,old/'ref',own
def pixels(path,sha):
    assert l.digest(path)==sha
    return eq.load(path,shape)
def finish_capture(scratch,data,source_path):
    for module in ('height_fields','run','capture_finish13'):
        sys.modules.pop(module,None)
    sys.path.insert(0,str(source_path))
    import height_fields
    assert Path(height_fields.__file__).parent==source_path
    import capture_finish13
    assert capture_finish13.finish==height_fields.finish
    sys.path.insert(0,str(source_path))
    from run import require_panoramas,light_proposal
    return capture_finish13.complete(scratch,data),require_panoramas,light_proposal
def transport(scene,st):
    limits=scene['limits']
    assert limits['clamp']==[st['sample_clamp_direct'],st['sample_clamp_indirect']]
    assert limits['blur']==st['blur_glossy']
    assert limits['bounces']==[st['diffuse_bounces'],st['glossy_bounces'],st['transmission_bounces']]
    assert limits['transparent_bounces']==st['transparent_max_bounces']
    assert limits['volume_bounces']==st['volume_bounces'] and scene['bounces']==st['max_bounces']
    assert scene['frame']==st['frame'] and [scene['width'],scene['height']]==st['res']

def capture(l,key,src,base,scratch,st,job,env):
    assert not st['compositor'] and scratch.parent.is_mount()
    from_source=tree/"bench/production"
    cfg=dict(out=str(scratch),name=key,height=1080,runs=3,chunks=1,ref=False,seed=17431,part=0,parts=1)
    env.update(NB_BENCH_MEASURE_LAUNCH=1,NB_BENCH_TIMEOUT_S=180,NB_RENDER_CORE=0,NB_CORE_TRACE=0,
         NB_ADAPTIVE=0,RAYON_NUM_THREADS=5,NB_CLAMP_INDIRECT=int(st['sample_clamp_indirect']>0),
         NB_FILTER_GLOSSY=int(st['blur_glossy']>0),NB_OIDN_DEVICE='metal',NB_DENOISER='quality',NB_OIDN_PREFILTER='accurate')
    data=job('capture',[l.blender,'-b','--factory-startup','-Y','--disable-depsgraph-on-file-load','-t','5',src,
        '--python-exit-code','2','-P',from_source/'capture.py','--',json.dumps(dict(cfg,spp=0,tag='capture_scene'))])
    maps,require_panoramas,light_proposal=finish_capture(scratch,data,from_source)
    l.write(maps,base/'material-maps.json')
    scene=require_panoramas(scratch)
    transport(scene,st)
    proposal=light_proposal(scene)
    if proposal!='auto':env['NB_STILL_GLOBAL_LIGHTS']=proposal
    proof={k:scene[k] for k in ('limits','width','height','bounces','frame')}
    proof.update(proposal=proposal,source=l.digest(src),files={f.name:l.digest(f) for f in scratch.iterdir() if f.is_file()})
    assert all(proof['files'][k]==v for k,v in maps['files'].items())
    l.write(proof,base/'controls.json')
    def draw(base,spp,suffix):
        path=base/('trace'+suffix)
        out=base/('post'+suffix)
        out.mkdir()
        tag='neo_'+str(spp)
        config=dict(cfg,spp=spp,tag=tag,profile='scene',capture_linear=True,smooth_falloff=True,sun_sampling='split',light_sampling=proposal)
        n=job(path.name,[l.binary.parent/'production',json.dumps(config)])
        require_saved(st,dict(config,**n))
        assert n['device']=='metal' and n['denoiser']=='oidn-quality-metal' and n['seeds']==[17431]*3
        assert [n['width'],n['height']]==st['res'] and len(n['ms'])==3 and min(n['ms'])>0
        assert len(n['denoise_ms'])==3 and min(n['denoise_ms'])>0
        shutil.move(scratch/(tag+'.f32'),out/'2.rgb')
        shutil.move(scratch/(tag+'.png'),out/'first.png')
        l.write(dict(sha=l.digest(out/'2.rgb'),spp=spp,seed=17431),out/'proof.json')
        return n['ms']
    return draw

ram=w/'ram-input'
assert ram.is_mount() and shutil.disk_usage(ram).free>2.3*2**30
c=cycles('cycles','32:17431:3',out/'cycles')
st=c['transport']
width,h=st['res']
assert h==1080
if key in ('classroom','monster'):
    for k in l.CONTROLS+l.LIMITS:assert st[k]==controls[k],k
shape=(h,width,3)
cr,=c['rows']
assert (cr['spp'],cr['seed'])==(32,seed)
l.log('Cycles',key,warm(cr['ms']))
assert not st['compositor']
from split14 import cross
l.write(cross(key,st),out/'display-cross.json')
common=cached_reference(c)
assert common
q,folder,owner=common
assert [(z['spp'],z['seed']) for z in q['rows']]==[(256,233),(256,9941)]
a,b=[pixels(folder/f"256-{z['seed']}.rgb",z['rgb_sha256']) for z in q['rows']]
assert not np.array_equal(a,b)
target=(a+b)*.5
del a,b
ref=dict(source=entry['sha256'],owner=owner,version=c['version'],cached=True,
         path=str(folder),seed=[233,9941],hashes=[z['rgb_sha256'] for z in q['rows']],
         target=hashlib.sha256(target).hexdigest())
l.write(ref,out/'reference.json')
cy=eq.score(pixels(out/'cycles'/f'32-{seed}.rgb',cr['rgb_sha256']),target)
def job(task,cmd):
    folder=base/task
    res=l.launch(folder,cmd,env)
    d,=[json.loads(x[7:]) for x in res.stdout.splitlines() if x.startswith('RESULT ')]
    peak,=[list(map(int,x.split()[1:])) for x in res.stderr.splitlines() if x.startswith('MEMORY_BYTES ')]
    l.write(dict(result=d,peak=peak,after=memory(l)),folder/'result.json')
    return d
def subtree(tag):
    return sp.check_output(['git','rev-parse',stages[tag]+':bench/production'])
with tempfile.TemporaryDirectory(dir=ram) as temp:
    base=out
    draw=capture(l,key,src,out,Path(temp),st,job,env)
    if switched:
        cases=[('baseline','tests',0),('before','directional',0),('off','emit',0),('r1off','speedR1',0),('r1on','speedR1',1),
               ('fcoff','speedFc',0),('fcon','speedFc',1)]
        plan=[(code+str(i),tag,flag) for i,order in enumerate((cases,cases[::-1])) for code,tag,flag in order]
    else:plan=[(tag,tag,0) for tag in names]
    for code,tag,active in plan:
        if l.timeleft()<45:
            if switched:raise SystemExit(74)
            break
        assert subtree(tag)==subtree(stage)
        if switched:
            space(730)
            executable=pick(tag,'production')
            env.pop('NB_STILL_EMITTER_COVERAGE',None)
            if active:env['NB_STILL_EMITTER_COVERAGE']=1
            assert env['NB_ADAPTIVE']==0 and 'NB_STILL_SPECIALIZE' not in env
        else:executable=bind(tag,'production')
        base=out/code
        base.mkdir()
        wall=draw(base,12,'')
        f=base/'post/2.rgb'
        neo=eq.score(pixels(f,l.read(base/'post/proof.json')['sha']),target)
        quality=bool(eq.passes(neo,cy))
        assert quality==bool(l.passes(neo,cy))
        data=dict(meta,stage=tag,tree=l.head,binary=l.digest(executable),reference=ref['target'],backend='production',
             seed=seed,cap=12,neo=neo,cycles=cy,ms=wall,cy_ms=cr['ms'],warm=warm(wall),cy_warm=warm(cr['ms']),quality=quality)
        l.write(data,base/'quality.json')
        l.log('production',key,tag,quality,warm(wall),warm(cr['ms']),neo['noise_pct'],cy['noise_pct'],neo['bias_pct'])
        retire(f)
        if tag not in ('base','aux'):retire(base/'post/first.png')
retire(out/'cycles'/f'32-{seed}.rgb')
