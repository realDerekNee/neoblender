"""R16 measurement with a shared local reference per element and independent renderer invocations."""
from common16 import *
import numpy as np,subprocess as sp
label,_,key,*names=sys.argv[1:]
assert key=='volume' and 'coverage' not in names
assert names=={
 'volumeRef':['base'],
 'volumeStable':'base transmission layered-tests normal glass-test textures bump direct'.split(),
 'volumeLater':'direct exposure scalar zero contact1 contact2 contact3 cpu'.split(),
}[label]
raise SystemExit('Quarantined: R16 Metal faults on the single-pass 640 workload.')
before=l.o
l.o=r/label
shutil.copyfile(before/'saved-controls.json',l.o/'saved-controls.json')
bind(names[0],'gpu_bench')
def row(res,prefix):
    x,=[json.loads(z[len(prefix):]) for z in res.stdout.splitlines() if z.startswith(prefix)]
    return x
def neo(l,base,scene,src,w,h,spp,seed,flags,runs,caption):
    f=base/f'neo-{seed}'
    opts=dict(NB_DEVICE='gpu',NB_BENCH_LINEAR=1,NB_PHYSICS_REFERENCE=0,NB_SCENE_TRANSPORT=l.flag(caption),
              NB_RENDER_CORE=1,NB_DENOISER='quality',NB_OIDN_DEVICE='metal',BENCH_REQUIRE_GPU=1,BENCH_DEVICE='gpu',DENOISE=1,SEED=seed,RAYON_NUM_THREADS=4)
    opts.update(flags)
    assert all(x not in opts for x in ('NB_CLAMP_INDIRECT','NB_PHYSICS_UNCLAMPED'))
    if scene=='water':
        from risk14 import water_guard
        water_guard(opts,spp,seed)
    q=l.launch(f,[l.binary,'still',src,w,h,spp,runs,f],opts)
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
    if label=='volumeRef':
        ref,_=stream('reference',8)
        np.save(base/'reference/full.npy',ref)
        l.write(dict(owner=l.owner,source=l.digest(src),ir=l.digest(ir),file=l.digest(base/'reference/full.npy'),
           bytes=hashlib.sha256(ref.tobytes()).hexdigest(),settings=l.from_file(l.o,'volume')),base/'proof.json')
        return
    from receipts16 import good
    previous=r/'volumeRef/volume'
    proof=l.read(previous/'proof.json')
    assert good[proof['owner']]=='volumeRef'
    assert l.digest(src)==proof['source'] and l.digest(ir)==proof['ir']
    assert proof['file']==l.digest(previous/'reference/full.npy')
    c,ms=stream('cycles',4)
    l.log('volume cycles',ms)
    settings=l.from_file(l.o,'volume')
    ref=l.load(previous/'reference/full.npy')
    assert settings==proof['settings'] and hashlib.sha256(ref.tobytes()).hexdigest()==proof['bytes']
    reference=hashlib.sha256(ref.tobytes()).hexdigest()
    cs=l.score(c,ref)
    l.write(dict(cycles=cs,ms=ms,reference=reference),base/'reference.json')
    for name in names:
        if l.timeleft()<56:break
        bind(name,'gpu_bench')
        assert sp.check_output([l.binary.parent/'volume_ir',src])==ir.read_bytes()
        n,t=neo(l,base/name,'volume',src,1920,1080,640,42,
                dict(v,NB_WAVEFRONT=0,NB_ADAPTIVE=0.01,NB_CORE_FOCUS=80,NB_CORE_PACK=1),3,settings)
        l.write(dict(owner=l.owner,head=l.head,clean=l.eligible,seed=42,cycles=cs,cy_ms=ms,neo=l.score(n,ref),ms=t['warm_ms'],reference=reference),base/name/'quality.json')
        for path in (base/name/'neo-42').glob('*.f32'):retire(path)
        for path in (base/name/'neo-42').glob('*.png'):retire(path)
volume(l)
