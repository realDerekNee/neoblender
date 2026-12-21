"""R17 wavefront measurement with a shared local reference per element and independent renderer invocations."""
from r1common import *
import numpy as np,subprocess as sp
label,_,key,*names=sys.argv[1:]
assert key=='volume' and names==['aux','auxR1','auxR1','aux']
space(935)
start(label)
before=l.o
l.o=r/label/'repeat'
l.o.mkdir()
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
    def stream(label,count):
        folder=base/label;folder.mkdir()
        data=[]
        for i in range(count):
            l.require_budget(35)
            q=l.launch(folder/f'part{i}',[l.blender,'-b','--factory-startup','-Y','-t',4,'--python-exit-code',1,
               '-P','.integrate/rr15/volume-cy13.py','--',ir,folder,1920,256,i,count],
               dict(v,INTEGRATED_VOLUME_TIMED=int(label=='cycles')))
            r=row(q,'V2JSON ')
            assert r['transport']==l.from_file(l.o,'volume') and r['view']=='AgX' and r['ms']>0 and r['version']=='02f0899d78e3'
            assert r['seed']==(17431 if label=='cycles' else 117)+7919*i
            r['linear']=l.digest(folder/f'sample{i:03d}.npy');data.append(r)
            l.write(data,folder/'rows.json')
        assert len(set(k['linear'] for k in data))==count
        image=sum(l.load(folder/f'sample{i:03d}.npy') for i in range(count))/count
        np.save(folder/'linear.npy',image.astype('<f4'))
        for i in range(count):retire(folder/f'sample{i:03d}.npy')
        return image,sum(k['ms'] for k in data)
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
    c,ms=stream('cycles',4)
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
    retire(base/'cycles/linear.npy')
    l.write(dict(cycles=cs,ms=ms,reference=reference),base/'reference.json')
    for i,name in enumerate(names):
        space(760)
        assert l.timeleft()>=56
        pick(name,'gpu_bench')
        assert l.digest(l.binary.parent/'volume_ir')==l.read(r/'builds'/(name+'.json'))['sha256']['volume_ir']
        arm=str(i)+'-'+name
        assert sp.check_output([l.binary.parent/'volume_ir',src])==ir.read_bytes()
        n,t=neo(l,base/arm,'volume',src,1920,1080,640,42,
                dict(v,NB_WAVEFRONT=1,NB_ADAPTIVE=0.01,NB_DEBUG=1),3,settings)
        l.write(dict(stage=name,owner=l.owner,head=l.head,clean=l.eligible,seed=42,cycles=cs,cy_ms=ms,neo=l.score(n,ref),ms=t['warm_ms'],reference=reference),base/arm/'quality.json')
        for path in (base/arm/'neo-42').glob('*.f32'):retire(path)
        for path in (base/arm/'neo-42').glob('*.png'):retire(path)
volume(l)
