"""R16 isolated project gate. Capture once per distinct exporter, rerun every renderer."""
from common16 import *
import sysconfig,subprocess as sp,importlib,os
import numpy as np
from delivery_large13 import memory,source
from production14 import route
from scene_profile import require_saved
import tempfile
label,_,key,*names=sys.argv[1:]
assert (key,label) in [('monster','monsterPanel'),('spring','springPanel'),('spring','springPair')]
start(label)
assert os.path.ismount(w/'ram-input') and sp.check_output(['sysctl','-n','hw.memsize']).strip()==b'68719476736'
def select(name,mode):
    bind(name,mode)
    sub='bench/production' if mode=='production' else 'bench/huge'
    k=sp.check_output(['git','rev-parse',stages[name]+':'+sub],text=True).strip()
    if mode=='instanced':
        k+=sp.check_output(['git','rev-parse',stages[name]+':bench/integrated'],text=True).strip()
    return k
def export(name,mode):
    if mode=='instanced':
        sp.run(['git','diff','--quiet',stages[name],'--','bench/huge','bench/integrated','bench/first_frame','interop/web'],check=True)
        return Path('.')
    path=w/'tree'/name
    if not (path/'bench/production').exists():
        path.mkdir(parents=True,exist_ok=True)
        cmd=['git','archive',stages[name],'bench/production','interop/web']
        sp.run(['tar','-xf','-','-C',path],input=sp.check_output(cmd),check=True)
    return path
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

def main():
    global tree
    root=r/label
    base=root
    tree=Path.cwd()
    bind(names[0],'gpu_bench')
    src,entry=source(l,key)
    assert l.digest('target/release/libnbmesh.dylib')==l.digest(l.binary.parent/'libnbmesh.dylib')
    l.write(dict(source=entry,machine=memory(l)),base/'input.json')
    env=dict(NB_MATERIAL_NODES=1,NB_PACK_IMAGES=1,NB_LARGE_ATLAS=1,NB_CLAMP_INDIRECT=1,NB_PHYSICS_REFERENCE=0,INTEGRATED_FOOTPRINT='1')
    def job(label,cmd):
        sub=base/label
        q=l.launch(sub,cmd,env)
        r,=[json.loads(v[7:]) for v in q.stdout.splitlines() if v.startswith('RESULT ')]
        rss,=[tuple(map(int,v.split()[1:])) for v in q.stderr.splitlines() if v.startswith('MEMORY_BYTES ')]
        l.write(dict(result=r,peak=rss,after=memory(l)),sub/'result.json')
        return r
    def blend(label,script,cfg):
        entry=str(tree/f'bench/huge/{script}.py')
        if script=='composite' and not cfg.pop('has_compositor'):
            entry='.integrate/rr15/plain_output13.py'
        hooks=['-P','.integrate/rr15/seed14.py'] if script=='project' else []
        if script=='instanced':
            hooks=['-P',tree/'bench/integrated/compat/instance_entry.py']
        elif entry.endswith('bench/huge/composite.py'):
            hooks=['-P',tree/'bench/integrated/compat/compositor_entry.py']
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
    if names:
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
        # Untimed, same-model Cycles reference only. Both measured sides are new on the same ticket.
        folder=r.parent/'r14/final2/final'
        cached=folder/'huge'/key
        receipt=l.read(folder/('lease-'+key+'.json'))
        assert receipt['exclusive'] and receipt['scene']==key
        own=receipt['owner']
        check=(cached/'ref/run.log').read_text()
        assert ' lock '+own+' ' in check and ' end '+own+' 0' in check
        assert not any(e in check for e in ('DISCARD','kIOGPU','Metal retry','CPU fallback','GPU Hang'))
        raw=l.read(cached/'ref/result.json')['result']
        assert raw['transport']==st and raw['version']==q['version']=='02f0899d78e3'
        assert st['backend']=='GPU'
        assert st['compositor']==info['compositor']
        assert l.read(cached/'route.json')['features']['compositor']==st['compositor']
        assert not st['compositor'] or mode=='instanced'
        assert l.read(cached/'input.json')['source']['sha256']==entry['sha256']==l.digest(src)
        assert [(row['spp'],row['seed']) for row in raw['rows']]==[(256,233),(256,9941)]
        meta=dict(version=raw['version'],source=entry['sha256'],reference_folder=str(cached/'ref'),
                  reference_log=l.digest(cached/'ref/run.log'),ticket=own,transport=st,streams=[])
        for z in raw['rows']:
            file=cached/'ref'/f"256-{z['seed']}.rgb"
            assert l.digest(file)==z['rgb_sha256']
            meta['streams'].append(dict(seed=z['seed'],samples=256,sha=z['rgb_sha256']))
        l.write(meta,root/'shared-reference.json')
        def rgb(f):
            a=np.fromfile(f,dtype='<f4').reshape(shape)
            assert np.isfinite(a).all()
            return a.astype(float)
        a,b=[rgb(cached/'ref'/f'256-{seed}.rgb') for seed in (233,9941)]
        assert not np.array_equal(a,b)
        ref=(a+b)/2
        control=l.score(rgb(base/'cycles/32-17431.rgb'),ref)
        split=l.score(a,b)
        if key in ('monster','classroom'):
            from split14 import cross
            l.write(cross(key,st),root/'display-cross.json')
        l.write(dict(split=split,cycles=control,ref=hashlib.sha256(ref).hexdigest()),root/'reference.json')
    previous=None
    from contextlib import ExitStack
    with ExitStack() as clean:
      for name in names:
        base=root/name
        base.mkdir()
        exporter=select(name,mode)
        l.log('project',key,name,mode,exporter[:10])
        if l.timeleft()<48:
            l.log('STOP budget protection before',name)
            break
        if exporter!=previous:
            clean.close()
            tree=export(name,mode)
            staging=Path(clean.enter_context(tempfile.TemporaryDirectory(dir=Path('.integrate/rr16/ram-input').resolve())))
            scratch=Path(clean.enter_context(tempfile.TemporaryDirectory(dir=Path('.integrate/rr16').resolve())))
            if mode=='production':
                # Keep the untimed Blender input export in temporary working memory. Warm timings exclude file IO.
                scratch=staging
            previous=exporter
            origin=name
            cfg=dict(scene=key,blend=str(src),height=h,out=str(scratch))
            l.require_budget(32)
            if mode=='production':
                draw_regular=capture(l,key,src,base,scratch,st,job,env)
            else:
                assert staging.parent.is_mount() and shutil.disk_usage(staging.parent).total==5*2**30
                assert not any(staging.iterdir())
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
                for item in ('controls.json','programs.json'):
                    if (scratch/item).exists():shutil.copyfile(scratch/item,base/'capture'/item)
        l.write(dict(from_stage=origin,tree=stages[name],exporter=exporter,controls=l.digest(root/origin/'controls.json')),base/'export.json')
        primary=12
        def trial(spp):
            suffix='' if spp==primary else '-'+str(spp)
            l.require_budget(25)
            if mode=='production':
                ms=draw_regular(base,spp,suffix)
            else:
                assert spec['stats']==cap['stats'] and l.digest(scratch/'native.json')==l.read(root/origin/'controls.json')['native_sha']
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
        n=l.score(rgb(base/'post'/'2.rgb'),ref)
        l.write(dict(pair=first,neo=n,cycles=control,split=split,passes=l.passes(n,control)),base/'quality.json')
        if mode=='instanced':
            # The full output is hashed and scored. Never keep two copies of a private, three-frame scratch buffer.
            for i in range(3):
                film=scratch/f'{i}.film'
                assert not film.is_symlink() and film.parent.parent.resolve()==Path('.integrate/rr16').resolve()
                film.unlink()
        for path in (base/'post').iterdir():
            if path.suffix in ('.rgb','.png','.exr'):retire(path)
main()
