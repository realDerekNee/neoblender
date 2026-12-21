"""R17. Whole project, live Metal + Blender, paired against today's Cycles 32.
Only immutable linear reference streams may be reused across rounds.
"""
from r1common import *
import numpy as np,tempfile,sysconfig
from delivery_large13 import memory
from seed14 import verify as verify_seeds
label,_,key,stage=sys.argv[1:]
assert key in ('spring','junk','lone-monk','barcelona-pavilion')
raise SystemExit('Archived. R1 instance comparison stopped after GPU Hang. Do not replay.')
space(945)
assert stage=='aux' and (w/'current').read_text().strip()==stages[stage]
tree=w/'src'
sys.path.insert(0,str(tree/'bench/integrated'))
sys.modules.pop('release_policy',None)
from paired_instance import check_trace,warm,layer_samples
import equal_noise as eq
assert Path(eq.__file__).resolve().is_relative_to(tree)
start(label)
out=r/label/'repeat'
out.mkdir()
if key in ('classroom','monster'):
    controls=l.from_file(l.o,key)
    src=Path(controls['path'])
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
def run(task,script,config,hook=None):
    folder=out/task
    flags=dict(env)
    if task.startswith('post'):flags.update(R17_OWN_INSTANCED=str(prog))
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
def score(data,folder,owner):
    assert all(data[k]==c[k] for k in ('transport','version','configured','project_device'))
    assert [(z['spp'],z['seed']) for z in data['rows']]==[(256,233),(256,9941)]
    a,b=[pixels(folder/f"256-{z['seed']}.rgb",z['rgb_sha256']) for z in data['rows']]
    assert not np.array_equal(a,b)
    target=(a+b)*.5
    del a,b
    ref=dict(source=entry['sha256'],owner=owner,version=c['version'],cached=owner!=l.owner,
             path=str(folder),seed=[233,9941],hashes=[z['rgb_sha256'] for z in data['rows']],
             target=hashlib.sha256(target).hexdigest())
    l.write(ref,out/'reference.json')
    cy=eq.score(pixels(out/'cycles'/f'32-{seed}.rgb',cr['rgb_sha256']),target)
    neo=eq.score(pixels(out/phase/'2.rgb',post['rows'][-1]['sha']),target)
    checks=dict(meta,reference=ref['target'],seed=seed,cap=12,budgets=budgets,neo=neo,cycles=cy,
        ms=wall,cy_ms=cr['ms'],warm=warm(wall),cy_warm=warm(cr['ms']),quality=bool(eq.passes(neo,cy)))
    assert checks['quality']==bool(l.passes(neo,cy))
    checks.update(output=post['rows'][-1]['sha'],control=cr['rgb_sha256'])
    l.write(checks,out/phase/'quality.json')
    l.log('scored',key,checks['quality'],warm(wall),warm(cr['ms']),neo['noise_pct'],cy['noise_pct'],neo['bias_pct'])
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
layers=[name for name,active,_ in st['layers'] if active]
assert layers and (st['compositor'] or len(layers)==1)
compat=tree/'bench/integrated/compat'
with tempfile.TemporaryDirectory(dir=ram) as scratch:
    folders={name:str(Path(scratch)/f'layer{i}') for i,name in enumerate(layers)}
    for i,name in enumerate(layers):
        Path(folders[name]).mkdir()
        run(f'capture{i}','instanced.py',dict(cfg,view_layer=name,out=folders[name],bulk_mesh=True,
            edits=None,seal=False,pillow=sysconfig.get_paths()['purelib']),compat/'instance_entry.py')
    old=cached_reference(c)
    assert old
    alt=ram/'auxR1/src'
    binary=ram/'auxR1/bin/instanced'
    link=alt/'target/release/examples/instanced'
    if not link.exists():
        link.parent.mkdir(parents=True,exist_ok=True)
        link.symlink_to(binary)
    assert link.resolve()==binary
    for sub in ('bench/huge','bench/integrated/compat'):
        for f in (alt/sub).rglob('*.py'):
            assert l.digest(f)==l.digest(tree/f.relative_to(alt))
    for seq,stage in enumerate(['aux','auxR1','auxR1','aux']):
        space(784)
        assert l.timeleft()>54
        phase='post'+str(seq)
        tree=alt if stage=='auxR1' else w/'src'
        prog=pick(stage,'instanced')
        assert prog.resolve()==(tree/'target/release/examples/instanced').resolve()
        compat=tree/'bench/integrated/compat'
        meta.update(stage=stage,tree=l.head,binary=l.digest(prog))
        active=st['compositor']
        post=run(phase,'composite.py' if active else 'plain_output.py',dict(cfg,live=True,denoise=False,guides=False,
            use_denoising=st['use_denoising'],seed=seed,width=width,spp=12,count=3,layer_sources=folders,
            source=folders[layers[0]],out=str(out/phase),compositor='project'),compat/'compositor_entry.py' if active else None)
        for k in ('configured','project_device','version'):assert c[k]==post[k],k
        for k in ('camera','frame','view','look','exposure','gamma'):assert st[k]==post[k],k
        traces=post['layer_traces'] if 'layer_traces' in post else {layers[0]:post['trace']}
        assert set(traces)==set(layers)
        budgets={}
        for name,trace in traces.items():
            override,=[samples for layer,enabled,samples in st['layers'] if enabled and layer==name]
            budgets[name]=layer_samples(post.get('layer_mode','USE'),12,override)
            check_trace(trace,st,budgets[name],seed)
        wall=[z['ms'] for z in post['rows']]
        l.log('Neo',key,warm(wall))
        for i,row in enumerate(post['rows']):
            f=out/phase/f'{i}.rgb'
            assert l.digest(f)==row['sha']
            if i<2:retire(f)
        score(*old)
        retire(out/phase/'2.rgb')
        # Retain the verified linear digest and live timings, not four diagnostic copies.
        for mask in ('*.png','static-*.exr'):
            for f in (out/phase).glob(mask):retire(f)
retire(out/'cycles'/f'32-{seed}.rgb')
for f in (out/'cycles').glob('*.png'):retire(f)
