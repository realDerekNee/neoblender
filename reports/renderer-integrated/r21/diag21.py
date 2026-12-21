"""Diagnostic only. No scoring without reference. No per-file differences in cap, guiding or score."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path('.integrate/rr21').resolve()))
import camlane21
sys.modules['lane21']=camlane21
from common21 import *
import numpy as np,tempfile,sysconfig
from delivery_large13 import memory
from seed14 import verify as verify_seeds
label,_,key,stage,*seeds=sys.argv[1:]
assert key in ('lone-monk','barcelona-pavilion','racing-car','scanlands','junk','spring','classroom','monster')
assert key in ('scanlands','racing-car') and stage=='record' and seeds==['17431','7927']
tree=w/'bridges'/stage
sys.path.insert(0,str(tree/'bench/integrated'))
sys.modules.pop('release_policy',None)
from paired_instance import check_trace,warm,layer_samples,check_pair,check_sampling,camera_plan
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
        allowed={name:sorted({layer_samples(mode,48,n) for mode in ('USE','IGNORE','BOUNDED')})
                 for name,active,n in st['layers'] if active}
        if stage=='record':flags.update(NB_PROGRESS_BANDS=1,NB_LIMIT_SERIAL=int(stage=='serial'))
        flags.update(R21_CHECK_UNIFORM=1,R17_OWN_INSTANCED=str(prog),R17_LAYER_LIMITS=json.dumps(allowed))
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
from adaptive_dispatch21 import audit_dispatch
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

        loc=r/'evidence'/('scanSlice' if key=='scanlands' else 'racePass')
        assert l.read(loc/'input.json')['source']==entry and not l.read(loc/'manifest.json')['rc']
        controls=l.read(loc/'ref/result.json')['result']
        st=controls['transport']
        width,h=st['res']
        assert h==1080 and width%8!=0 and st['backend']=='GPU'
        assert not st['use_denoising'] and not st['use_adaptive_sampling']
        if key=='racing-car':
            c=cycles(ctag,f'32:{seed}:3',out/ctag)
            assert c['transport']==st
            cr,=c['rows']
        else:
            c=controls
        l.write(st,out/'source-controls.json')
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
                    l.write({k:detail.get(k) for k in ('lamps','lamp_curves','lamp_ranges','light_tree','stats','camera','width','height','depth_alpha_threshold','camera_passes')},out/f'{num}-capture{i}/features.json')
            active=st['compositor']
            spp,guides=camera_plan(st)
            assert (spp,guides)==(48,True)
            post=run(ntag,'composite.py' if active else 'plain_output.py',dict(cfg,live=True,live_shared=True,uniform=True,denoise=guides,guides=guides,
                use_denoising=st['use_denoising'],seed=seed,width=width,spp=spp,count=3,layer_sources=folders,
                source=folders[layers[0]],out=str(out/ntag),compositor='project'),compat/'compositor_entry.py' if active else None)
            if key=='racing-car':check_pair(c,post,spp,seed,guides,guides,uniform=True)
            for k in ('configured','project_device','version'):assert c[k]==post[k],k
            for k in ('camera','frame','view','look','exposure','gamma'):assert st[k]==post[k],k
            traces=post['layer_traces'] if 'layer_traces' in post else {layers[0]:post['trace']}
            assert set(traces)==set(layers)
            budgets={}
            for name,trace in traces.items():
                override,=[samples for layer,enabled,samples in st['layers'] if enabled and layer==name]
                budgets[name]=layer_samples(post.get('layer_mode','USE'),spp,override)
                check_trace(trace,st,budgets[name],seed)
                if stage=='serial' and trace['stages']==1:assert trace['serial_scheduled']
                check_sampling(trace,budgets[name])
                frames=audit_dispatch(trace)
                l.write(frames,out/ntag/('receipt-'+str(list(traces).index(name))+'.json'))
            wall=[z['ms'] for z in post['rows']]
            l.log('Neo',key,warm(wall))
            for i,row in enumerate(post['rows']):
                f=out/ntag/f'{i}.rgb'
                assert l.digest(f)==row['sha']
                if i<2:retire(f)

        l.write(dict(seed=seed,neo=wall,cycles=cr['ms'] if key=='racing-car' else None,owner=l.owner,stage=stage,budgets=budgets,scorable=False),out/f'fragment-{num}.json')
        retire(out/ntag/'2.rgb')
        if key=='racing-car':retire(out/ctag/f'32-{seed}.rgb')
finally:
    done.set()
    monitor.join()
    l.write(dict(initial=initial,samples=idle_log,errors=failures),out/'continuous.json')
assert not failures and idle_log, failures
assert l.eligibility()
