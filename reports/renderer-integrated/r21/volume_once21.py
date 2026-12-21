"""One-shot control diagnostic, one Cycles call, identical scene controls and independent timed Neo run."""
from common21 import *
import numpy as np,subprocess as sp
label,_,key,*names=sys.argv[1:]
assert key=='volume' and names
before=l.o
l.o=start(label)
shutil.copyfile(before/'saved-controls.json',l.o/'saved-controls.json')
bind(names[0],'gpu_bench')
def row(res,prefix):
    x,=[json.loads(z[len(prefix):]) for z in res.stdout.splitlines() if z.startswith(prefix)]
    return x
def neo(l,base,scene,src,w,h,spp,seed,flags,runs,caption):
    f=base/f'neo-{seed}'
    opts=dict(NB_DEVICE='gpu',NB_BENCH_LINEAR=1,NB_PHYSICS_REFERENCE=0,NB_SCENE_TRANSPORT=l.flag(caption),
              NB_RENDER_CORE=0,NB_CORE_TRACE=0,NB_DENOISER='quality',NB_OIDN_DEVICE='metal',BENCH_REQUIRE_GPU=1,BENCH_DEVICE='gpu',DENOISE=1,SEED=seed,RAYON_NUM_THREADS=4)
    opts.update(flags)
    assert all(x not in opts for x in ('NB_CLAMP_INDIRECT','NB_PHYSICS_UNCLAMPED'))
    if scene=='water':
        from risk14 import water_guard
        water_guard(opts,spp,seed)
    q=l.launch(f,[l.binary,'still',src,w,h,spp,runs,f],opts)
    assert 'metal wf ' in q.stderr and 'vol true' in q.stderr
    l.require_effective(q.stderr,caption)
    t,=[json.loads(k) for k in q.stdout.splitlines() if k.startswith('{')]
    hot,=[json.loads(k[10:]) for k in q.stderr.splitlines() if k.startswith('BENCH_HOT ')]
    assert t['device']=='metal' and hot['seed']==seed and t['spp']==hot['cap']==spp and len(hot['ms'])==runs-1 and min(hot['ms'])>0
    l.require_metal_filter(opts,t)
    assert t['warm_ms']==sorted(hot['ms'])[len(hot['ms'])//2]
    raw=f/f'{src.stem}_{spp}spp.f32'
    l.write(dict(head=l.head,owner=l.owner,scene=scene,clean=l.eligible,row=t,hot=hot,raw=l.digest(raw)),f/'result.json')
    l.log(scene,'neo',seed,t['warm_ms'],t['denoiser'])
    return l.load(raw,(h,w,3)),t
def volume(l):
    sys.path.insert(0,str(l.root/'bench/volume/v2'))
    from products import shot
    base=l.o/'volume';base.mkdir(exist_ok=False)
    src=base/'035.nb';src.write_text(shot('phone',35/59))
    ir=base/'scene.json';ir.write_bytes(sp.check_output([l.binary.parent/'volume_ir',src]))
    v=dict(NB_VOLUME_PROFILE='scene',INTEGRATED_VOLUME_SETTINGS=str(l.o/'volume-controls.json'))
    def once():
        folder=base/'cycles';folder.mkdir()
        l.require_budget(180)
        script=Path(__file__).resolve().with_name('cy_once21.py')
        q=l.launch(folder/'single',[l.blender,'-b','--factory-startup','-Y','-t',4,'--python-exit-code',1,
                     '-P',script,'--',ir,folder,1920,1024,0,1],dict(v,INTEGRATED_VOLUME_TIMED=1))
        x=row(q,'V2JSON ')
        assert x['transport']==l.from_file(l.o,'volume') and x['view']=='AgX' and x['ms']>0 and x['version']=='02f0899d78e3'
        assert x['spp']==1024 and x['renders']==1 and x['seed']==17431
        assert not x['adaptive'] and not x['denoise'] and (x['height'],x['width'])==(1080,1920)
        file=folder/'sample000.npy'
        img=l.load(file)
        assert img.shape==(1080,1920,3) and np.isfinite(img).all()
        x.update(linear=l.digest(file),script=l.digest(script),owner=l.owner)
        l.write([x],folder/'rows.json')
        return img,x['ms']
    # Cache only the unmeasured reference, never a Cycles time or a Neo result.
    previous=r.parent/'r14/final'
    owned=l.read(previous/'lease-volume.json')
    assert owned['exclusive'] and owned['scene']=='volume'
    owner=owned['owner']
    old=previous/'volume'
    assert l.digest(src)==l.digest(old/'035.nb') and l.digest(ir)==l.digest(old/'scene.json')
    assert l.digest(l.root/'.integrate/rr15/volume-cy13.py')==l.digest('.integrate/rc14/volume-cy13.py')
    cached=old/'reference'
    data=l.read(cached/'rows.json')
    assert len(data)==8 and len(set(z['linear'] for z in data))==8
    c,ms=once()
    settings=l.from_file(l.o,'volume')
    full=np.zeros((1080,1920,3),np.float64)
    for i,z in enumerate(data):
        f=cached/f'part{i}'
        req=l.read(f/'request.json')
        assert list(map(str,req['command'][-4:]))==['1920','256',str(i),'8']
        log=(f/'run.log').read_text()
        assert ' lock '+owner+' ' in log and ' end '+owner+' 0' in log
        assert not any(k in log for k in ['DISCARD','Metal retry','CPU fallback','kIOGPU'])
        assert z['seed']==117+i*7919 and z['transport']==l.from_file(l.o,'volume')
        assert z['version']=='02f0899d78e3' and z['view']=='AgX' and len(z['device'])==1 and 'Apple M4 Pro' in z['device'][0]
        rgb=cached/f'sample{i:03d}.npy'
        assert l.digest(rgb)==z['linear']
        full+=l.load(rgb)
    ref=full/8
    reference=hashlib.sha256(ref.tobytes()).hexdigest()
    l.write(dict(folder=str(cached),owner=owner,source=l.digest(src),ir=l.digest(ir),ref=reference,
        files=[z['linear'] for z in data],transport=z['transport'],device=z['device']),base/'ref-proof.json')
    cs=l.score(c,ref)
    retire(base/'cycles/sample000.npy')
    l.write(dict(cycles=cs,ms=ms,reference=reference),base/'reference.json')
    assert names==['candidate']
    for name,budget,goal in [('candidate',896,.008)]:
        if l.timeleft()<65:raise RuntimeError('no budget for complete sweep')
        bind('candidate','gpu_bench')
        assert sp.check_output([l.binary.parent/'volume_ir',src])==ir.read_bytes()
        n,t=neo(l,base/name,'volume',src,1920,1080,budget,42,
                dict(v,NB_WAVEFRONT=1,NB_ADAPTIVE=goal,NB_DEBUG=1),3,settings)
        l.write(dict(owner=l.owner,head=l.head,clean=l.eligible,seed=42,cap=budget,adaptive=goal,cycles=cs,cy_ms=ms,neo=l.score(n,ref),ms=t['warm_ms'],reference=reference),base/name/'quality.json')
        display=base/'views'
        display.mkdir()
        for kind,img in [('reference',ref),('cycles',c),('neo',n)]:np.save(display/(kind+'.npy'),img)
        q=l.launch(base/'display',[l.blender,'-b','--factory-startup','-Y','-t',3,'--python-exit-code',2,'-P',r/'volume_view21.py','--',display])
        meta=[json.loads(line[6:]) for line in q.stdout.splitlines() if line.startswith('AGX21 ')]
        assert [m['key'] for m in meta]==['reference','cycles','neo'] and meta[0]['input']==reference
        for item in meta:
            j=item['key']
            assert item['png']==l.digest(display/(j+'.png'))
            retire(display/(j+'.npy'))
        l.write(meta,display/'receipt.json')
        for path in (base/name/'neo-42').glob('*.f32'):retire(path)

volume(l)
