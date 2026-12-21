"""Spring renderer-only safety diagnostics. No Cycles clock and no speedup."""
from common20 import *
import numpy as np,tempfile,sysconfig
from delivery_large13 import memory
from seed14 import verify as verify_seeds
label,_,key,stage,*seeds=sys.argv[1:]
assert key in ('lone-monk','barcelona-pavilion','racing-car','scanlands','junk','spring','classroom','monster')
assert (w/'current').read_text().strip()==stages[stage]
assert stage in ('candidate','density','serial','progress','prior','sce6d29c','hard3fab6d','hard2872fd')
assert key not in ('scanlands','racing-car') or stage in ('serial','progress')
assert key!='spring' or stage=='serial'
assert key=='spring' and stage=='serial' and seeds==['17431','7927']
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
    if key=='scanlands':raise RuntimeError('preflight separate reference first')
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
        # No timed Cycles render. Project metadata comes from the authenticated local high sample pair.
        refdir=r.parent/'r14/final2/final/huge/spring/ref'
        source=l.read(refdir/'result.json')['result']
        c={k:source[k] for k in ('transport','version','configured','project_device')}
        assert c['version']=='02f0899d78e3'
        q,folder,ref_owner=cached_reference(c)
        assert [(z['spp'],z['seed']) for z in q['rows']]==[(256,233),(256,9941)]
        assert folder==refdir
        st=c['transport']
        width,h=st['res']
        assert h==1080
        if key in ('classroom','monster'):
            for k in l.CONTROLS+l.LIMITS:assert st[k]==controls[k],k
        shape=(h,width,3)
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
            post=run(ntag,'composite.py' if active else 'plain_output.py',dict(cfg,live=True,live_shared=True,denoise=guides,guides=guides,
                use_denoising=st['use_denoising'],seed=seed,width=width,spp=12,count=3,layer_sources=folders,
                source=folders[layers[0]],out=str(out/ntag),compositor='project'),compat/'compositor_entry.py' if active else None)
            assert not st["compositor"] or "layer_traces" in post
            for k in ('configured','project_device','version'):assert c[k]==post[k],k
            for k in ('camera','frame','view','look','exposure','gamma'):assert st[k]==post[k],k
            traces=post['layer_traces'] if 'layer_traces' in post else {layers[0]:post['trace']}
            assert set(traces)==set(layers)
            budgets={}
            for name,trace in traces.items():
                override,=[samples for layer,enabled,samples in st['layers'] if enabled and layer==name]
                budgets[name]=layer_samples(post.get('layer_mode','USE'),12,override)
                check_trace(trace,st,budgets[name],seed)
                assert trace['stages']==1 and trace['serial_scheduled'] and trace['denoiser']=='metal_oidn' and trace['denoise_guides']
                frames=audit_dispatch(trace)
                l.write(frames,out/ntag/('receipt-'+str(list(traces).index(name))+'.json'))
            wall=[z['ms'] for z in post['rows']]
            l.log('Neo',key,warm(wall))
            for i,row in enumerate(post['rows']):
                f=out/ntag/f'{i}.rgb'
                assert l.digest(f)==row['sha']
                if i<2:retire(f)

        ref=sum(pixels(folder/f"256-{z['seed']}.rgb",z['rgb_sha256']) for z in q['rows']) * .5
        point=eq.score(pixels(out/ntag/'2.rgb',post['rows'][-1]['sha']),ref)
        retire(out/ntag/'2.rgb')
        l.write(dict(**meta,seed=seed,order=num,diagnostic=True,neo_raw=post['rows'][-1]['sha'],
               cap=12,budgets=budgets,ms=wall,warm=warm(wall),reference=hashlib.sha256(ref).hexdigest(),
               neo=point,ref_ticket=ref_owner,submission_summary={k:audit_dispatch(t) for k,t in traces.items()}),out/f'resident-{num}.json')
finally:
    done.set()
    monitor.join()
    l.write(dict(initial=initial,samples=idle_log,errors=failures),out/'continuous.json')
assert not failures and idle_log, failures
assert l.eligibility()
