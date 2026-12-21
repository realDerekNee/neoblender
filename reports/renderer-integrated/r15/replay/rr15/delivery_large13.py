"""Integrated optional instancing. Preserve original controls, whole compositor and file provenance."""
import sys,json,sysconfig,shutil,statistics,os,subprocess as sp,time,ctypes as ct
import numpy as np
from pathlib import Path
def primary_cap(mode,final):
    # The archived preflight pair used 32. The Spring 32/17431 baseline hung.
    # Before any held-out project is inspected, pin every instanced project to 12.
    if mode not in ('production','instanced'):raise ValueError('invalid project route')
    return 12 if final and mode=='instanced' else 32

def extra_caps(final,untuned,mode):
    return (12,) if final and not untuned and mode=='production' else ()

def source(l,key):
    if key in ('monster','classroom'):
        saved=l.from_file(l.o,key)
        path=Path(saved['path'])
        assert l.digest(path)==saved['sha256']
        return path,dict(source=str(path),sha256=saved['sha256'],size=path.stat().st_size)
    if key not in ('spring','junk'):
        from delivery13 import blind_source
        return blind_source(key)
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
def run(l,key,*,pilot=None):
    src,entry=source(l,key)
    from release_policy import select_backend
    assert select_backend(src)=='instanced'
    l.log('same build',src.suffix,'profile=scene')
    assert l.digest('target/release/libnbmesh.dylib')==l.digest(l.binary.parent/'libnbmesh.dylib')
    if pilot is not None:assert l.o.name=='r14' and pilot=='monster_graph' and key=='monster'
    base=l.o/'huge'/(pilot or key)
    base.mkdir(exist_ok=False,parents=True)
    l.write(dict(source=entry,head=l.head,machine=memory(l)),base/'input.json')
    scratch=l.root/'.integrate/rr15'/('delivery-'+key)
    scratch.mkdir(exist_ok=False)
    # Keep timed handoff on the usual volume. Only untimed instance exports are staged.
    staging=scratch.parent/'ram-input'/scratch.name
    assert not staging.exists()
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
            entry='.integrate/rr15/plain_output13.py'
        hooks=['-P','.integrate/rr15/seed14.py'] if script=='project' else []
        if script=='instanced':
            hooks=['-P','bench/integrated/compat/instance_entry.py']
        elif entry=='bench/huge/composite.py':
            hooks=['-P','bench/integrated/compat/compositor_entry.py']
        return job(label,[l.blender,'-b','--factory-startup','-Y','-t','6','--python-exit-code','1',*hooks,'-P',entry,'--',json.dumps(cfg)])
    def cy(label,sweep):
        conf=dict(dest=str(base/label),scene=key,src=str(src),backend='cycles',rigs=False,debug=False,compositor='project',profile='scene',sweep=sweep)
        q=blend(label,'project',conf)
        st=q['transport']
        from seed14 import verify as verify_seeds
        records=[json.loads(r.split(' ',1)[1]) for r in (base/label/'run.log').read_text().splitlines() if r.startswith('INTEGRATED_SEED_END ')]
        verify_seeds(records,conf,st)
        assert st['backend']=='GPU' and st['rt']=='ON' and len(st['devices'])==1 and 'Apple M4 Pro' in st['devices'][0]
        assert q['version']=='02f0899d78e3' and q['persistent'] and q['configured']==q['project_device']
        for z in q['rows']:
            assert min(z['ms'])>0 and z['rgb_sha256']==l.digest(base/label/f"{z['spp']}-{z['seed']}.rgb")
        return q
    def draw():
        # Acquire both timings before investing a remaining slot in independent raw streams.
        from production14 import route, capture
        mode,info=route(l,src,base)
        q=cy('cycles','32:17431:3')
        st=q['transport']
        assert all(info[k]==st[k] for k in ('compositor','camera','frame'))
        w,h=st['res']
        shape=(h,w,3)
        l.log('Cycles',st['res'],q['rows'][0]['ms'])
        assert h==1080
        if key in ('monster','classroom'):
            src_settings=l.from_file(l.o,key)
            for k in l.CONTROLS+l.LIMITS:
                assert st[k]==src_settings[k],(k,st[k],src_settings[k])
        cfg=dict(scene=key,blend=str(src),height=h,out=str(scratch))
        l.require_budget(32)
        if mode=='production':
            draw_regular=capture(l,key,src,base,scratch,st,job,env)
        else:
            assert staging.parent.is_mount() and shutil.disk_usage(staging.parent).total==5*2**30
            staging.mkdir()
            cap=blend('capture','instanced',dict(cfg,out=str(staging),bulk_mesh=True,edits=None,seal=False,pillow=sysconfig.get_paths()['purelib']))
            # Each input is the exact file produced by Blender. New .film outputs stay on disk.
            files=list(staging.iterdir())
            for path in files:
                assert path.is_file() and not path.is_symlink() and path.suffix!='.film'
                (scratch/path.name).symlink_to(path)
            l.write(dict(input_bytes=sum(p.stat().st_size for p in files),count=len(files),
                         temp_capacity=5*2**30,film_on_original_volume=scratch.stat().st_dev==base.stat().st_dev),
                    base/'capture'/'stage.json')
            assert scratch.stat().st_dev==base.stat().st_dev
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
        from delivery13 import BLIND,DEST
        primary=primary_cap(mode,l.o==DEST)
        def trial(spp):
            suffix='' if spp==primary else '-'+str(spp)
            l.require_budget(25)
            if mode=='production':
                ms=draw_regular(spp,suffix)
            else:
                assert spec['stats']==cap['stats'] and l.digest(scratch/'native.json')==l.read(base/'controls.json')['native_sha']
                n=job('trace'+suffix,[l.binary.parent/'instanced',scratch,spp,17431,3,'trial'])
                assert n['spp']==spp and n['seed']==17431 and 'Apple M4 Pro' in n['device'] and n['metal_rt'] and n['cycles_directional']
                assert np.array_equal(np.array(n['effective_controls'],np.float32),np.array(controls,np.float32))
                assert [n['width'],n['height']]==[w,h]
                for i in range(3):
                    # The camera export stays fixed. Replace only this ticket's private scratch film.
                    (scratch/f'trial-{i}.film').replace(scratch/f'{i}.film')
                p=blend('post'+suffix,'composite',dict(cfg,compositor='project',has_compositor=st['compositor'],source=str(scratch),out=str(base/('post'+suffix)),spp=spp,count=3,width=w,auto_threads=False))
                assert all(p[k]==st[k] for k in ['view','look']) and p['configured']==q['configured']
                if not st['compositor']:
                    assert p['version']==q['version'] and p['compositor'] is False and p['passes']==[0]
                    assert all(p[k]==st[k] for k in ('gamma','exposure','camera','frame'))
                ms=[a+b+z['ms'] for a,b,z in zip(n['ms'],n['handoff_ms'],p['rows'],strict=True)]
                assert len(ms)==3 and min(ms)>0 and l.digest(base/('post'+suffix)/'2.rgb')==p['rows'][2]['sha']
            cy_ms=q['rows'][0]['ms']
            l.log('integrated including handoff and compositor',ms)
            pair=dict(backend=mode,scene=key,cap=spp,seed=17431,owner=l.owner,head=l.head,clean=l.eligible,source=entry,cy_ms=cy_ms,ms=ms,preflight_only=(l.o.name!='final'))
            l.write(pair,base/('timed'+suffix+'.json'))
            return pair
        first=trial(primary)
        l.require_budget(25)
        raw=cy('ref','256:233:1,256:9941:1')
        assert raw['transport']==st
        def rgb(f):
            a=np.fromfile(f,dtype='<f4').reshape(shape)
            assert np.isfinite(a).all()
            return a.astype(float)
        a,b=[rgb(base/'ref'/f'256-{seed}.rgb') for seed in (233,9941)]
        assert not np.array_equal(a,b)
        ref=(a+b)/2
        def compare(pair):
            suffix='' if pair['cap']==primary else '-'+str(pair['cap'])
            l.write(dict(pair=pair,split=l.score(a,b),neo=l.score(rgb(base/('post'+suffix)/'2.rgb'),ref),
                         cycles=l.score(rgb(base/'cycles/32-17431.rgb'),ref)),base/('quality'+suffix+'.json'))
        compare(first)
        # Never change samples by name or after looking at held-out results.
        for count in extra_caps(l.o==DEST,key in BLIND,mode):
            # Preserve the mandatory first observation if a supplementary tier won't fit.
            if l.timeleft()<85 or shutil.disk_usage(base).free<1300*2**20:
                l.log('bounded sweep ends before tier',count)
                break
            compare(trial(count))
    try:draw()
    finally:
        # Only discard files generated in this new, unique export directory.
        l.write(dict(bytes=sum(x.stat().st_size for x in scratch.rglob('*') if x.is_file()),after=memory(l)),base/'end.json')
        shutil.rmtree(scratch)
        if staging.is_dir() and staging.parent.is_mount() and not staging.is_symlink():
            shutil.rmtree(staging)
