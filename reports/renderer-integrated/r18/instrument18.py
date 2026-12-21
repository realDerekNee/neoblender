"""Diagnostic on one unmodified resident film. Instrumented timing excluded."""
from common18 import *
import subprocess as sp,os
import numpy as np,tempfile,sysconfig
from delivery_large13 import memory
from seed14 import verify as verify_seeds
label,_,key,stage,*seeds=sys.argv[1:]
assert stage=='aovProbe' and key=='perfume_glass'
assert not (w/'src/bench/huge/bridge/sky_coefficients.py').exists()
assert (w/'current').read_text().strip()==stages[stage]
tree=w/'src'
sys.path.insert(0,str(tree/'bench/integrated'))
sys.modules.pop('release_policy',None)
from paired_instance import check_trace,warm,layer_samples,check_pair,camera_plan
import equal_noise as eq
assert Path(eq.__file__).resolve().is_relative_to(tree)
out=start(label)
if key=='perfume_glass':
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
meta=dict(diagnostic=True,uniform=True,source=entry,scene=key,owner=l.owner,tree=l.head,binary=l.digest(prog),machine=memory(l),stage=stage)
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
        if task.startswith('post') and '-' not in task:flags.update(NB_CAMERA_CHECK=str(folder))
        allowed={name:sorted({layer_samples(mode,12,n) for mode in ('USE','IGNORE','BOUNDED')})
                 for name,active,n in st['layers'] if active}
        flags.update(R17_OWN_INSTANCED=str((tree/'target/release/examples/instanced').resolve()),R17_LAYER_LIMITS=json.dumps(allowed))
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
def cached_reference(control):
    if key=='perfume_glass':return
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
    neo=eq.score(pixels(out/ntag/'2.rgb',post['rows'][-1]['sha']),target)
    assert not st['compositor'] and post['trace']['noisy_guides']
    planes={}
    baseline=pixels(out/ntag/'2.rgb',post['rows'][-1]['sha'])
    for kind,(path,sha,sha_tree,sha_exe) in alternates.items():
        raw=pixels(path,sha)
        planes[kind]=dict(metrics=eq.score(raw,target),sha=sha,tree=sha_tree,executable=sha_exe,
            differs=float(np.abs(raw-baseline).max()),mae=float(np.abs(raw-baseline).mean()),
            passed=bool(l.passes(eq.score(raw,target),cy)))
        retire(path)
    for kind in ('prior','sent','guided','albedo','unguided'):
        path=out/ntag/(kind+'.f32')
        sha=l.digest(path)
        raw=pixels(path,sha)
        planes[kind]=dict(metrics=eq.score(raw,target),sha=sha,
            differs=float(np.abs(raw-baseline).max()),mae=float(np.abs(raw-baseline).mean()),
            passed=bool(l.passes(eq.score(raw,target),cy)))
        retire(path)
    l.write(dict(owner=l.owner,stage=stage,seed=seed,scene=key,tree=l.head,diagnostic=True,ref=ref['target'],
        scored=neo,cycles=cy,planes=planes),out/f'policies-{num}.json')
    checks=dict(meta,order=num,cy_raw=cr['rgb_sha256'],neo_raw=post['rows'][-1]['sha'],reference=ref['target'],seed=seed,cap=12,budgets=budgets,neo=neo,cycles=cy,
        ms=wall,cy_ms=cr['ms'],warm=warm(wall),cy_warm=warm(cr['ms']),quality=bool(eq.passes(neo,cy)))
    assert checks['quality']==bool(l.passes(neo,cy))
    l.write(checks,out/f'quality-{num}.json')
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
        if key=='perfume_glass':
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
            spp,guides=camera_plan(st)
            assert (spp,guides)==(12,True)
            # Do not infer a delta across two separate reference renders. Compare residents
            # on the same immutable export in this diagnostic process, under the same lease.
            assert not active and len(layers)==1
            alternates={}
            link=tree/'target/release/examples/instanced'
            assert link.is_symlink() and link.resolve()==prog
            for option in ['upBase','up362']:
                assert not sp.check_output(['git','diff','--name-only',stages[stage],stages[option],'--','bench'])
                path=w/'bin'/option/'instanced'
                meta2=l.read(path.parent/'build.json')
                assert meta2['tree']==stages[option] and l.digest(path)==meta2['sha256']['instanced']
                assert link.resolve()==prog
                slot=ntag+'-'+option
                def point_to(p):
                    slotlink=link.with_name('temporary-probe-link')
                    slotlink.symlink_to(p)
                    os.replace(slotlink,link)
                try:
                    point_to(path)
                    check=run(slot,'composite.py' if active else 'plain_output.py',dict(cfg,live=True,live_shared=True,uniform=True,denoise=guides,guides=guides,
                        use_denoising=st['use_denoising'],seed=seed,width=width,spp=12,count=3,layer_sources=folders,
                        source=folders[layers[0]],out=str(out/slot),compositor='project'),compat/'compositor_entry.py' if active else None)
                    check_pair(c,check,spp,seed,guides,guides,uniform=True)
                    for k in ('configured','project_device','version'):assert c[k]==check[k],k
                    for k in ('camera','frame','view','look','exposure','gamma'):assert st[k]==check[k],k
                    check_trace(check['trace'],st,12,seed)
                    assert check['trace']['noisy_guides'] and len(check['rows'])==3
                    for i,row in enumerate(check['rows']):
                        f=out/slot/f'{i}.rgb'
                        assert l.digest(f)==row['sha']
                        if i<2:retire(f)
                    alternates[option]=(f,row['sha'],stages[option],l.digest(path))
                finally:
                    point_to(prog)
                assert link.resolve()==prog
            post=run(ntag,'composite.py' if active else 'plain_output.py',dict(cfg,live=True,live_shared=True,uniform=True,denoise=guides,guides=guides,
                use_denoising=st['use_denoising'],seed=seed,width=width,spp=12,count=3,layer_sources=folders,
                source=folders[layers[0]],out=str(out/ntag),compositor='project'),compat/'compositor_entry.py' if active else None)
            check_pair(c,post,spp,seed,guides,guides,uniform=True)
            for k in ('configured','project_device','version'):assert c[k]==post[k],k
            for k in ('camera','frame','view','look','exposure','gamma'):assert st[k]==post[k],k
            traces=post['layer_traces'] if 'layer_traces' in post else {layers[0]:post['trace']}
            assert set(traces)==set(layers)
            budgets={}
            for name,trace in traces.items():
                override,=[samples for layer,enabled,samples in st['layers'] if enabled and layer==name]
                budgets[name]=layer_samples(post.get('layer_mode','USE'),12,override)
                check_trace(trace,st,budgets[name],seed)
                assert trace['wave_bands']>=1 and min(trace['submission_ms'])>0 and len(trace['submission_ms'])==len(trace['ms'])*trace['spp']//trace['sample_group']*(trace['wave_bands']+int(bool(trace['deferred'])))
            wall=[z['ms'] for z in post['rows']]
            l.log('Neo',key,warm(wall))
            for i,row in enumerate(post['rows']):
                f=out/ntag/f'{i}.rgb'
                assert l.digest(f)==row['sha']
                if i<2:retire(f)

        old=cached_reference(c)
        if old is None and num==1:
            if l.timeleft() < 65:raise RuntimeError('insufficient time for a full reference')
            old=cycles('ref','256:233:1,256:9941:1',out/'ref'),out/'ref',l.owner
        if old is None:old=prior_ref
        score(*old)
        prior_ref=old
        retire(out/ctag/f'32-{seed}.rgb')
        retire(out/ntag/'2.rgb')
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
