"""Integrated optional instancing. Preserve original controls, whole compositor and file provenance."""
import sys,json,sysconfig,shutil,statistics,os,subprocess as sp,time,ctypes as ct
import numpy as np
from pathlib import Path
def source(l,key):
    if key not in ('spring','junk'):raise ValueError(key)
    entry=l.read(l.old/'readme-preflight/sources.json')['spring' if key=='spring' else 'junk-shop']
    path=l.report.parent/'.scene-library/dl'/entry['source']
    assert path.stat().st_size==entry['size'] and l.digest(path)==entry['sha256']
    return path,entry
def guard(l):
    # Add memory checks to the process monitor. Don't drop the FIFO or the collision tests.
    original=l.api.competitors
    peak=[0,0]
    lib=ct.CDLL(None)
    def sample(pid):
        x=(ct.c_uint64*64)()
        return 0 if lib.proc_pid_rusage(int(pid),4,x) else max(x[9],x[30])
    def watch(job,counters):
        busy=original(job,counters)
        rss=sample(job.pid)
        other=0
        for row in sp.check_output(['ps','-ax','-o','pid=,rss=,comm='],text=True).splitlines():
            pid,kb,cmd=row.split(None,2)
            if Path(cmd).name=='MTLCompilerService':other+=max(int(kb)*1024,sample(pid))
        peak[0]=max(peak[0],rss);peak[1]=max(peak[1],rss+other)
        if peak[0]>24*2**30 or peak[1]>27*2**30 or shutil.disk_usage(l.o).free<800*2**20:
            print('DISCARD native memory/disk budget',peak,file=sys.stderr,flush=True)
            raise RuntimeError('device footprint guard')
        return busy
    import atexit
    atexit.register(lambda:print('MEMORY_BYTES',*peak,file=sys.stderr))
    l.api.competitors=watch
def memory(l):
    return {key:sp.check_output(cmd,text=True).strip() for key,cmd in [('swap',['sysctl','vm.swapusage']),('vm',['vm_stat']),('pressure',['memory_pressure','-Q'])]}
def run(l,key):
    src,entry=source(l,key)
    assert l.digest('target/release/libnbmesh.dylib')==l.digest(l.binary.parent/'libnbmesh.dylib')
    base=l.o/'huge'/(key+'plain')
    base.mkdir(exist_ok=False,parents=True)
    l.write(dict(source=entry,head=l.head,machine=memory(l)),base/'input.json')
    scratch=l.root/'.integrate'/('huge13-'+key+'-plain')
    scratch.mkdir(exist_ok=False)
    env=dict(NB_MATERIAL_NODES=1,NB_PACK_IMAGES=1,NB_LARGE_ATLAS=1,NB_CLAMP_INDIRECT=1,NB_PHYSICS_REFERENCE=0,INTEGRATED_FOOTPRINT='1')
    def job(label,cmd):
        sub=base/label
        q=l.launch(sub,cmd,env)
        r,=[json.loads(v[7:]) for v in q.stdout.splitlines() if v.startswith('RESULT ')]
        rss,=[tuple(map(int,v.split()[1:])) for v in q.stderr.splitlines() if v.startswith('MEMORY_BYTES ')]
        l.write(dict(result=r,peak=rss,after=memory(l)),sub/'result.json')
        return r
    def blend(label,script,cfg):
        entry=f'bench/huge/{script}.py'
        if script=='composite' and not cfg.pop('has_compositor'):
            entry='.integrate/plain_output13.py'
        return job(label,[l.blender,'-b','--factory-startup','-Y','-t','6','--python-exit-code','1','-P',entry,'--',json.dumps(cfg)])
    def cy(label,sweep):
        conf=dict(dest=str(base/label),scene=key,src=str(src),backend='cycles',rigs=False,debug=False,compositor='project',sweep=sweep)
        q=blend(label,'project',conf)
        st=q['transport']
        assert st['backend']=='GPU' and st['rt']=='ON' and len(st['devices'])==1 and 'Apple M4 Pro' in st['devices'][0]
        assert q['version']=='02f0899d78e3' and q['persistent'] and q['configured']==q['project_device']
        for z in q['rows']:
            assert min(z['ms'])>0 and z['rgb_sha256']==l.digest(base/label/f"{z['spp']}-{z['seed']}.rgb")
        return q
    def draw():
        # Acquire both timings before investing a remaining slot in independent raw streams.
        q=cy('cycles','32:17431:3')
        st=q['transport']
        w,h=st['res']
        shape=(h,w,3)
        l.log('Cycles',st['res'],q['rows'][0]['ms'])
        assert h==1080
        cfg=dict(scene=key,blend=str(src),height=h,out=str(scratch))
        l.require_budget(32)
        cap=blend('capture','instanced',dict(cfg,bulk_mesh=True,edits=None,seal=False,pillow=sysconfig.get_paths()['purelib']))
        spec=l.read(scratch/'native.json')
        camera=spec['camera']
        controls=[[st[k] for k in names] for names in [
            ('max_bounces','diffuse_bounces','glossy_bounces','transmission_bounces'),
            ('transparent_max_bounces','volume_bounces','blur_glossy','filter_width'),
            ('sample_clamp_direct','sample_clamp_indirect','caustics_reflective','caustics_refractive')]]
        l.write(dict(camera=camera,expected=controls,stats=spec['stats'],frame=spec['frame'],native_sha=l.digest(scratch/'native.json')),base/'controls.json')
        assert camera[6:9]==controls and spec['frame']==st['frame'] and spec['stats']==cap['stats']
        for name in ('controls.json','programs.json'):
            if (scratch/name).exists():shutil.copyfile(scratch/name,base/'capture'/name)
        spp=12 if key=='spring' else 8
        l.require_budget(25)
        n=job('trace',[l.binary.parent/'instanced',scratch,spp,17431,3,'trial'])
        assert n['spp']==spp and n['seed']==17431 and 'Apple M4 Pro' in n['device'] and n['metal_rt'] and n['cycles_directional']
        assert np.array_equal(np.array(n['effective_controls'],np.float32),np.array(controls,np.float32))
        assert [n['width'],n['height']]==[w,h]
        for i in range(3):(scratch/f'trial-{i}.film').rename(scratch/f'{i}.film')
        p=blend('post','composite',dict(cfg,compositor='project',has_compositor=st['compositor'],source=str(scratch),out=str(base/'post'),spp=spp,count=3,width=w,auto_threads=False))
        assert all(p[k]==st[k] for k in ['view','look']) and p['configured']==q['configured']
        if not st['compositor']:
            assert p['version']==q['version'] and p['compositor'] is False and p['passes']==[0]
            assert all(p[k]==st[k] for k in ('gamma','exposure','camera','frame'))
        ms=[a+b+z['ms'] for a,b,z in zip(n['ms'],n['handoff_ms'],p['rows'],strict=True)]
        assert len(ms)==3 and min(ms)>0 and l.digest(base/'post/2.rgb')==p['rows'][2]['sha']
        cy_ms=q['rows'][0]['ms']
        l.log('integrated including handoff and compositor',ms)
        pair=dict(scene=key,cap=spp,seed=17431,owner=l.owner,head=l.head,clean=l.eligible,source=entry,cy_ms=cy_ms,ms=ms,preflight_only=False)
        l.write(pair,base/'timed.json')
        l.require_budget(25)
        raw=cy('ref','128:233:1,128:9941:1')
        assert raw['transport']==st
        def rgb(f):
            a=np.fromfile(f,dtype='<f4').reshape(shape)
            assert np.isfinite(a).all()
            return a.astype(float)
        a,b=[rgb(base/'ref'/f'128-{seed}.rgb') for seed in (233,9941)]
        assert not np.array_equal(a,b)
        ref=(a+b)/2
        l.write(dict(pair=pair,split=l.score(a,b),neo=l.score(rgb(base/'post/2.rgb'),ref),
                     cycles=l.score(rgb(base/'cycles/32-17431.rgb'),ref)),base/'quality.json')
    try:draw()
    finally:
        # Only discard files generated in this new, unique export directory.
        l.write(dict(bytes=sum(x.stat().st_size for x in scratch.rglob('*') if x.is_file()),after=memory(l)),base/'end.json')
        shutil.rmtree(scratch)

if __name__=='__main__':
    import lane13 as l
    import frozen13
    frozen13.verify()
    assert l.owner and l.api.LOCK.read_text().strip()==l.owner
    l.budget=425
    l.eligible=l.eligibility()
    l.write(dict(owner=l.owner,head=l.head,scene='junkplain',exclusive=l.eligible,limit=l.budget),l.o/'lease-junkplain.json')
    if not l.eligible:raise SystemExit(75)
    prior=l.read(l.o/'huge/junk/cycles/result.json')['result']['transport']
    assert prior['compositor'] is False and 'ValueError: camera framing' in (l.o/'huge/junk/post/run.log').read_text()
    run(l,'junk')
