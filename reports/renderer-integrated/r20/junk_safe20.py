"""Bounded R19 controls. Ignore wall clocks with extra filter calls. No live reuse."""
from common20 import *
import numpy as np,tempfile,sysconfig
from delivery_large13 import memory
from seed14 import verify as verify_seeds
label,_,key,stage,*seeds=sys.argv[1:]
assert key in ('lone-monk','barcelona-pavilion','racing-car','scanlands','junk','spring','classroom','monster')
assert (w/'current').read_text().strip()==stages[stage]
assert stage=='boundedProbe' and key=='junk'
assert key!='scanlands'
assert key!='spring' or seeds==['17431']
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
        flags.update(NB_COMPARE_FILTERS=1,NB_OIDN_QUALITY='high',NB_OIDN_PREFILTER='none',NB_BOUNDED_STATIC=int(mode=='capped'),NB_PROGRESS_BANDS=1,R17_OWN_INSTANCED=str(prog),R17_LAYER_LIMITS=json.dumps(allowed))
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
    cy=eq.score(pixels(out/ctag/f'32-{seed}.rgb',cr['rgb_sha256']),target)
    assert post['rows'][0]['sha']==post['rows'][1]['sha']
    standard=eq.score(pixels(out/ntag/'1.rgb',post['rows'][1]['sha']),target)
    neo=eq.score(pixels(out/ntag/'2.rgb',post['rows'][-1]['sha']),target)
    times=trace['last_filter_probe_ms']
    assert len(times)==5 and min(times)>0 and not trace['noisy_guides'] and not trace.get('adaptive')
    checks=dict(meta,filter_only=True,mode=mode,order=num,cy_raw=cr['rgb_sha256'],neo_raw=post['rows'][-1]['sha'],reference=ref['target'],seed=seed,cap=12,budgets=budgets,neo=neo,cycles=cy,
        standard=standard,standard_raw=post['rows'][1]['sha'],standard_ok=bool(eq.passes(standard,cy)),
        prefilter_ms=(times[1]+times[4])/2,noisy_ms=(times[2]+times[3])/2,cold_abba=times,quality=bool(eq.passes(neo,cy)))
    assert checks['quality']==bool(l.passes(neo,cy))
    l.write(checks,out/f'quality-{num}.json')
    l.log('isolated filter',key,seed,checks['prefilter_ms'],checks['noisy_ms'],standard['noise_pct'],neo['noise_pct'],cy['noise_pct'])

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
    assert key=='junk' and stage=='boundedProbe' and seeds==['17431']
    seed=17431
    ctag='cycles1'
    c=cycles(ctag,f'32:{seed}:3',out/ctag)
    st=c['transport']
    width,h=st['res']
    assert h==1080
    shape=(h,width,3)
    cr,=c['rows']
    assert (cr['spp'],cr['seed'])==(32,seed)
    l.log('Cycles',key,warm(cr['ms']))
    layers=[name for name,active,_ in st['layers'] if active]
    assert len(layers)==1 and not st['compositor']
    old=cached_reference(c)
    assert old is not None
    # Reversed pairs use each camera's original bridge. The R19 watchdog failure
    # was fixed 12 + continuous noisy guides on R19. Never run that combination.
    pairs=[('boundedProbe','feedback'),('boundedProbe','capped')]
    order=pairs+pairs[::-1]
    import contextlib
    with contextlib.ExitStack() as stack:
      cache={}
      for num,(name0,mode) in enumerate(order,1):
        assert l.timeleft()>50
        ntag='post'+str(num)
        tree=w/'bridges'/name0
        prog=bind(name0,'instanced')
        assert prog.resolve()==(tree/'target/release/examples/instanced').resolve()
        assert l.digest(tree/'target/release/libnbmesh.dylib')==l.digest(bind(name0,'libnbmesh.dylib'))
        meta.update(stage=name0,tree=l.head,binary=l.digest(prog),rule=mode,diagnostic=True)
        export='boundedProbe'
        compat=tree/'bench/integrated/compat'
        if export not in cache:
            scratch=stack.enter_context(tempfile.TemporaryDirectory(dir=out))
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
            cache[export]=folders
        folders=cache[export]
        guides=mode!='raw'
        spp=12
        post=run(ntag,'plain_output.py',dict(cfg,live=True,live_shared=True,uniform=mode=='uniform',denoise=guides,guides=guides,
            use_denoising=st['use_denoising'],seed=seed,width=width,spp=12,count=3,layer_sources=folders,
            source=folders[layers[0]],out=str(out/ntag),compositor='project'),None)
        t=post['trace']
        assert t['stages']==5 and bool(t.get('noisy_guides'))==(mode=='uniform') and t['spp']==12
        wall=[z['ms'] for z in post['rows']]
        row=dict(stage=name0,tree=l.head,order=num,mode=mode,export=export,trace=t['trace_ms'],warm_trace=warm(t['trace_ms']),denoise=t['denoise_ms'],warm_filter=warm(t['denoise_ms']),noisy=bool(t.get('noisy_guides')),
                 total=wall,warm=wall[1],sha=[z['sha'] for z in post['rows']],stages=t['stages'],group=t['sample_group'],
                 bands=t.get('wave_bands'),submissions=len(t.get('submission_ms',[]))//3,peak=max(t.get('submission_ms') or [0]))
        l.write(row,out/f'ablation-{num}.json')
        l.log('Neo',num,name0,mode,row['warm'],row['warm_trace'],row['submissions'])
        check_pair(c,post,spp,seed,guides,guides)
        budgets={layers[0]:12}
        check_trace(t,st,12,seed)
        audited=audit_dispatch(t)
        trace=t
        l.write(audited,out/f'commands-{num}.json')
        for i,rec in enumerate(post['rows']):
            f=out/ntag/f'{i}.rgb'
            assert l.digest(f)==rec['sha']
            if i==0:retire(f)
        score(*old)
        retire(out/ntag/'1.rgb')
        retire(out/ntag/'2.rgb')
    retire(out/ctag/f'32-{seed}.rgb')
finally:
    done.set()
    monitor.join()
    l.write(dict(initial=initial,samples=idle_log,errors=failures),out/'continuous.json')
assert not failures and idle_log, failures
assert l.eligibility()
