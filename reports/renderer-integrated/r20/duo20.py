"""Paired camera test. No per-file differences in cap, guiding or score."""
from common20 import *
import numpy as np,tempfile,sysconfig
from delivery_large13 import memory
from seed14 import verify as verify_seeds
label,_,key,stage,*seeds=sys.argv[1:]
assert key in ('lone-monk','barcelona-pavilion','racing-car','scanlands','junk','spring','classroom','monster')
assert (w/'current').read_text().strip()==stages[stage]
assert stage in ('candidate','density','serial','progress','prior','sce6d29c','hard3fab6d','hard2872fd')
assert key in ('classroom','monster') and stage=='candidate' and seeds==['17431','7927']
assert key!='spring' or stage=='serial'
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
def run(task,script,config,hook=None):
    assert not failures,failures
    folder=out/task
    flags=dict(env)
    if task.startswith('post'):
        allowed={name:sorted({layer_samples(mode,12,n) for mode in ('USE','IGNORE','BOUNDED')})
                 for name,active,n in st['layers'] if active}
        if stage in ('progress','serial'):flags.update(NB_PROGRESS_BANDS=1,NB_LIMIT_SERIAL=int(stage=='serial'))
        flags.update(R17_OWN_INSTANCED=str(prog),R17_LAYER_LIMITS=json.dumps(allowed))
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
    job=dict(cfg,src=str(src),backend='cycles',cycles_control=True,rigs=False,debug=False,compositor='project',dest=str(dest),sweep=sweep)
    data=run(task,'project.py',job,v/'seed14.py')
    st=data['transport']
    assert st['backend']=='GPU' and st['rt']=='ON' and len(st['devices'])==1 and 'Apple M4 Pro' in st['devices'][0]
    assert data['version']=='02f0899d78e3' and data['persistent'] and data['configured']==data['project_device']
    for z in data['rows']:
        assert min(z['ms'])>0 and z['rgb_sha256']==l.digest(dest/f"{z['spp']}-{z['seed']}.rgb")
    return data
from dispatch20 import audit_dispatch
def cached_reference(control):
    folder=w/'tmp'/('ref-'+key)
    if folder.exists():
        stamp=l.read(folder/'receipt.json')
        loc=r/'evidence'/stamp['label']
        m=l.read(loc/'manifest.json')
        assert not m['rc'] and m['owner']==stamp['owner'] and stamp['source']==entry['sha256']
        q=l.read(loc/'ref/result.json')['result']
        assert all(q[k]==control[k] for k in ('transport','version','configured','project_device'))
        return q,folder,stamp['owner']
    if key=='scanlands' and not os.getenv('R20_VERIFIED_TILE'):raise RuntimeError('preflight separate reference first')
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
def display_linear(ref,folder):
    from PIL import Image
    source=src
    ctl=l.read(folder/'result.json')['result']
    assert ctl['transport']==st
    dest=out/'mean.png'
    cfg=dict(blend=str(source),controls=ctl['transport'],out=str(dest),check=True,sources=[[str(folder/f'256-{i}.rgb'),sha] for i,sha in zip([233,9941],ref['hashes'])],version=ref['version'])
    p=l.launch(out/'convert',[l.blender,'-b','--factory-startup','-Y','-t',3,'--python-exit-code',2,'-P',r/'linear_display20.py','--',json.dumps([cfg])])
    receipt,=[json.loads(x[8:]) for x in p.stdout.splitlines() if x.startswith('DISPLAY ')]
    assert receipt['linear_sha256']==ref['target'] and receipt['png_sha256']==l.digest(dest)
    def rgb(f):return np.asarray(Image.open(f).convert('RGB'),dtype=np.int16)
    delta=np.abs(rgb(folder/'256-233.png')-rgb(out/'mean.check.png'))
    receipt.update(sha=l.digest(r/'linear_display20.py'),version=ref['version'],owner=l.owner,scene=key,control_max=int(delta.max()),control_mae=float(delta.mean()))
    l.write(receipt,out/'display.json')
    l.log('mean conversion',key,receipt['control_max'],receipt['control_mae'])
    assert receipt['control_max']==0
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
    l.write(ref,out/f'reference-{num}.json')
    if key in ('racing-car','barcelona-pavilion','lone-monk','scanlands','classroom','monster'):
        if num==1 and not suffix:display_linear(ref,folder)
        else:assert ref==l.read(out/'reference-1.json')
    cy=eq.score(pixels(out/ctag/f'32-{seed}.rgb',cr['rgb_sha256']),target)
    neo=eq.score(pixels(out/ntag/'2.rgb',post['rows'][-1]['sha']),target)
    checks=dict(meta,order=num,cy_raw=cr['rgb_sha256'],neo_raw=post['rows'][-1]['sha'],reference=ref['target'],seed=seed,cap=12,budgets=budgets,neo=neo,cycles=cy,
        ms=wall,cy_ms=cr['ms'],warm=warm(wall),cy_warm=warm(cr['ms']),quality=bool(eq.passes(neo,cy)))
    assert checks['quality']==bool(l.passes(neo,cy))
    l.write(checks,out/f'quality-{num}{suffix}.json')
    l.log('scored',key,checks['quality'],warm(wall),warm(cr['ms']),neo['noise_pct'],cy['noise_pct'],neo['bias_pct'])

ram=out
# Bridge the parent preflight sample across all four jobs. Each child still
# runs the ordinary full process / lock / memory checks every 650ms.
import threading
done=threading.Event()
failures=[]
idle_log=[]
initial=list(l.api.workers.previous)
def observe():
    try:
        last=time.monotonic()
        while not done.wait(.65):
            at=time.monotonic()
            if at-last>2.5:raise RuntimeError('gap in Studio snapshots')
            other=l.api.workers.screen([(p,'Blender') for p in initial],running=True)
            if other:raise RuntimeError(str(other))
            idle_log.append([time.time(),at-last,dict(l.api.workers.previous)])
            last=at
    except Exception as err:failures.append(repr(err))
monitor=threading.Thread(target=observe)
monitor.start()
try:
    assert shutil.disk_usage(ram).free>6*2**30
    assert seeds and len(set(seeds))==len(seeds) and all(int(x) in (17431,7927) for x in seeds)
    for num,seed in enumerate(map(int,seeds),1):
        ctag='cycles'+str(num)
        ntag='post'+str(num)
        assert l.timeleft()>95
        c=cycles(ctag,f'32:{seed}:3',out/ctag)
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
                run(f'{num}-capture{i}','instanced.py',dict(cfg,view_layer=name,out=folders[name],bulk_mesh=True,
                    edits=None,seal=False,pillow=sysconfig.get_paths()['purelib']),compat/'instance_entry.py')
                if i+1<len(layers):
                    from packed_streams import pack
                    pack(Path(folders[name]))
                spec=Path(folders[name])/'native.json'
                if spec.exists():
                    detail=l.read(spec)
                    l.write([dict(name=z.get('name'),graph=(z.get('node_graph') or {}).get('issues'),ops=[u[0] for u in (z.get('node_graph') or {}).get('ops',[])]) for z in detail.get('materials',[])],out/f'{num}-capture{i}/graphs.json')
                    l.write({k:detail.get(k) for k in ('lamps','lamp_curves','lamp_ranges','light_tree','stats','camera','width','height')},out/f'{num}-capture{i}/features.json')
            active=st['compositor']
            spp,guides=12,True
            assert (spp,guides)==(12,True)
            # Alternate arm order, with a common authenticated export on each seed.
            import subprocess as sp
            assert not active and len(layers)==1
            assert not sp.check_output(['git','diff','--name-only',stages['density'],stages['candidate'],'--','bench'])
            assert l.read(r/'evidence/densitySmoke/manifest.json')['rc']==0
            assert l.read(r/'evidence/densitySmoke/global-density.json')['max_diff']<=2e-5
            previous=tree,prog,meta
            order=['candidate','density']
            if num==2:order.reverse()
            old=cached_reference(c)
            assert old
            for arm in order:
                tree=w/'bridges'/arm
                prog=bind(arm,'instanced')
                assert (tree/'target/release/examples/instanced').resolve()==prog
                meta=dict(previous[2],stage=arm,tree=l.head,binary=l.digest(prog),arm_order=order)
                suffix='' if arm=='candidate' else '-density'
                ntag='post'+str(num)+suffix
                post=run(ntag,'composite.py' if active else 'plain_output.py',dict(cfg,live=True,live_shared=True,denoise=guides,guides=guides,
                    use_denoising=st['use_denoising'],seed=seed,width=width,spp=12,count=3,layer_sources=folders,
                    source=folders[layers[0]],out=str(out/ntag),compositor='project'),compat/'compositor_entry.py' if active else None)
                check_pair(c,post,spp,seed,guides,guides)
                for k in ('configured','project_device','version'):assert c[k]==post[k],k
                for k in ('camera','frame','view','look','exposure','gamma'):assert st[k]==post[k],k
                traces=post['layer_traces'] if 'layer_traces' in post else {layers[0]:post['trace']}
                assert set(traces)==set(layers)
                budgets={}
                for name,trace in traces.items():
                    override,=[samples for layer,enabled,samples in st['layers'] if enabled and layer==name]
                    budgets[name]=layer_samples(post.get('layer_mode','USE'),12,override)
                    check_trace(trace,st,budgets[name],seed)
                    if stage=='serial' and trace['stages']==1:assert trace['serial_scheduled']
                    frames=audit_dispatch(trace)
                    l.write(frames,out/ntag/('receipt-'+str(list(traces).index(name))+'.json'))
                wall=[z['ms'] for z in post['rows']]
                l.log('Neo',key,warm(wall))
                for i,row in enumerate(post['rows']):
                    f=out/ntag/f'{i}.rgb'
                    assert l.digest(f)==row['sha']
                    if i<2:retire(f)

                score(*old)
                retire(out/ntag/'2.rgb')
            tree,prog,meta=previous
            bind(stage,'instanced')
        retire(out/ctag/f'32-{seed}.rgb')
        if num==1:
            first=c
        else:
            assert all(first[x]==c[x] for x in ('transport','version','configured','project_device'))
            one,two=[l.read(out/f'quality-{i}.json') for i in (1,2)]
            assert one['reference']==two['reference'] and one['tree']==two['tree']
finally:
    done.set()
    monitor.join()
    l.write(dict(initial=initial,samples=idle_log,errors=failures),out/'continuous.json')
assert not failures and idle_log, failures
assert l.eligibility()
