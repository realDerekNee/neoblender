"""Only the new bounded queue path with synthetic evidence and a clean drain test."""
from common20 import *
import numpy as np
label,_,tag=sys.argv[1:]
out=start(label)
names=[tag]
before=l.o
l.o=out
shutil.copyfile(before/'saved-controls.json',out/'saved-controls.json')
bind(tag,'gpu_bench')
from guides20 import validate
validate(tag)

import re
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
    assert q.stderr.count('nb: bounded guides samples=8 lanes=4 inflight=1')==runs
    assert q.stderr.count('pixel_cap=8192 ')==runs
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
def water(l):
    from risk14 import WATER_SEEDS
    f=l.o/'water';f.mkdir(exist_ok=False)
    src=l.from_file(l.o,'water')
    original=src.copy()
    blend=f/'water.blend'
    nb=w/'src/bench/caustics/water.nb'
    assert l.digest(nb)==l.digest(root/'bench/caustics/water.nb')
    # Offline file export only. CLI spawns its own two short-lived Blender children.
    # No time or rendered data from this step enters the score.
    import subprocess as sp
    assert l.eligibility() and Path('../../.gpu-bench.lock').read_text().strip()==l.owner
    command=[bind(tag,'neoblender'),'eval',nb,'--blend',blend,'-W',640,'-H',360]
    with (out/'export-only.log').open('wb') as fd:
        sp.run(list(map(str,command)),check=True,stdout=fd,stderr=sp.STDOUT,timeout=45,
               env=dict(os.environ,NEOBLENDER_DAEMON='0',NEOBLENDER_BLENDER_MODE='oneshot',TMPDIR=str(f)))
    assert l.eligibility() and Path('../../.gpu-bench.lock').read_text().strip()==l.owner
    src=dict(original,path=str(blend),sha256=l.digest(blend))
    l.write(dict(generated=src,original=original,nb=l.digest(nb)),f/'origin.json')
    def cy(stage):
        seed=42 if stage=='raw' else 117
        dest=f/('cycles' if stage=='raw' else 'raw')
        dest.mkdir(exist_ok=True)
        q=l.launch(f/('job-'+stage),[l.blender,'-b','--factory-startup','-Y',src['path'],'--python-exit-code','1',
            '-P',Path(__file__).resolve().with_name('cy_water20.py'),'--','water',dest,stage,'8192' if stage=='raw' else dest,'scene'],
            dict(CAUSTICS_REFERENCE_SEED=seed,BENCH_CYCLES_SEED=seed))
        r=row(q,'ROW ')
        l.check(r['transport'],src)
        assert r['device']=='metal' and r['seed']==r['transport']['seed']==seed and len(r['gpus'])==1 and 'Apple M4 Pro' in r['gpus'][0]
        l.write(r,dest/(stage+'.json'))
        return r
    pieces=[]
    for offset in range(0,8192,1024):
        row0=cy('chunk'+str(offset))
        assert row0['spp']==row0['count']==1024 and row0['tile']==256 and row0['cap']==8192 and row0['offset']==offset and row0['seed']==117
        pieces.append(l.digest(row0['path']))
    assert len(set(pieces))==8
    redone=cy('combine')
    assert len(redone['means'])==8 and redone['seed_source']=='117'
    median=np.median(redone['means'])
    assert max(abs(median-np.asarray(redone['means'])))<.002*median+1e-4
    l.write(dict(parts=pieces,means=redone['means'],sha=l.digest(f/'raw/linear.npy')),f/'reference-proof.json')
    c=cy('raw')
    assert c['spp']==8192 and min(c['ms'])>0 and not c['adaptive'] and c['denoiser']=='none'
    l.log('water','cycles',c['warm_ms'])
    flags=dict(NB_WAVEFRONT=1,NB_CORE_DIFFUSE=0,NB_RENDER_CORE=0,NB_CORE_TRACE=0,NB_ADAPTIVE=.005,NB_OIDN_PREFILTER='accurate',NB_DEBUG=1,RAYON_NUM_THREADS=5,NB_GUIDE_BOUNDED=1,NB_GUIDE_COMPACT=4)
    ref=l.load(f/'raw/linear.npy')
    cs=l.score(l.load(f/'cycles/water.f32',ref.shape),ref)
    reference=l.digest(f/'raw/linear.npy')
    l.write(dict(cycles=cs,ms=c['warm_ms'],reference=reference),f/'reference.json')
    retire(f/'cycles/water.f32')
    retire(f/'raw/linear.npy')
    for name in names:
        if l.timeleft()<64:break
        bind(name,'gpu_bench')
        scores=[]
        for seed in WATER_SEEDS:
            l.require_budget(24)
            n,t=neo(l,f/name,'water',w/'src/bench/caustics/water.nb',640,360,256,seed,flags,3,src)
            for film in (f/name/f'neo-{seed}').iterdir():
                if film.suffix=='.f32':retire(film)
            scores.append(dict(seed=seed,ms=t['warm_ms'],linear=l.score(n,ref)))
            l.write(dict(owner=l.owner,head=l.head,clean=l.eligible,cycles=cs,cy_ms=c['warm_ms'],rows=scores,reference=reference),f/name/'quality.json')
water(l)
