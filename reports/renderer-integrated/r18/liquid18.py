"""Only the new bounded queue path with synthetic evidence and a clean drain test."""
from common18 import *
import numpy as np
label,_,tag=sys.argv[1:]
out=start(label)
names=[tag]
before=l.o
l.o=out
shutil.copyfile(before/'saved-controls.json',out/'saved-controls.json')
bind(tag,'gpu_bench')
from guides18 import validate
validate(tag)

import re
def archive(src,folder):
    old=r.parent/'r16/water/water'
    lease,=[x for x in csv.DictReader((old.parent.parent/'leases.csv').open()) if x['label']=='water']
    own=lease['owner']
    assert lease['exit']=='0' and int(lease['lease_s'])<570
    assert l.from_file(old.parent,'water')==src and l.digest(src['path'])==src['sha256']
    assert l.read(old/'cycles/raw.json')['version']=='02f0899d78e3'
    info=l.read(old/'raw/combine.json')
    assert info['spp']==8192 and info['seed']==117 and not info['denoise'] and not info['adaptive']
    target=l.read(old/'reference.json')['reference']
    assert l.digest(old/'raw/linear.npy')==target
    receipt=dict(owner=own,hash=target,source=src['sha256'],inputs=[],means=info['means'],render_version='02f0899d78e3')
    folder.mkdir(exist_ok=False)
    for stage in ('chunk0','chunk2048','chunk4096','chunk6144','combine'):
        path=old/('job-'+stage)
        entry=l.read(path/'request.json')
        assert entry['owner']==own and entry['exclusive_preflight'] and entry['program']==l.digest(l.blender)
        args=entry['command']
        assert Path(args[4]).resolve()==Path(src['path']).resolve() and args[-3]==stage and args[-1]=='scene'
        assert int(entry['flags']['CAUSTICS_REFERENCE_SEED'])==117 and args[-7]=='.integrate/rr15/water-cy13.py'
        log=(path/'run.log').read_text()
        assert ' lock '+own+' ' in log and ' end '+own+' 0' in log
        assert not re.search(r'(?mi)^DISCARD|GPU Hang|kIOGPU|MTLCommandBufferError|CPU fallback|Metal retry',log)
        row=l.read(old/'raw'/(stage+'.json'))
        assert row['transport']==info['transport'] and row['device']=='metal' and row['blender']=='5.3.0'
        assert len(row['gpus'])==1 and 'Apple M4 Pro' in row['gpus'][0]
        l.check(row['transport'],src)
        if stage!='combine':
            assert row['spp']==2048 and row['seed']==117 and row['offset']==int(stage[5:])
            item=old/'raw'/f"chunk_{row['offset']:06}_2048.exr"
            assert item.resolve()==Path(row['path']).resolve()
            dest=folder/item.name
            assert shutil.disk_usage(dest.parent).free>810*2**20
            shutil.copyfile(item,dest)
            assert l.digest(dest)==l.digest(item)
            receipt['inputs'].append(dict(stage=stage,digest=l.digest(item),owner=own,log=l.digest(path/'run.log')))
    assert len({z['digest'] for z in receipt['inputs']})==4
    l.write(receipt,folder.parent/'reference-proof.json')
    return receipt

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
    assert l.digest(src['path'])==src['sha256']
    def cy(stage):
        seed=42 if stage=='raw' else 117
        dest=f/('cycles' if stage=='raw' else 'raw')
        dest.mkdir(exist_ok=True)
        q=l.launch(f/('job-'+stage),[l.blender,'-b','--factory-startup','-Y',src['path'],'--python-exit-code','1',
            '-P','.integrate/rr15/water-cy13.py','--','water',dest,stage,'8192' if stage=='raw' else dest,'scene'],
            dict(CAUSTICS_REFERENCE_SEED=seed,BENCH_CYCLES_SEED=seed))
        r=row(q,'ROW ')
        l.check(r['transport'],src)
        assert r['device']=='metal' and r['seed']==r['transport']['seed']==seed and len(r['gpus'])==1 and 'Apple M4 Pro' in r['gpus'][0]
        l.write(r,dest/(stage+'.json'))
        return r
    cached=archive(src,f/'raw')
    redone=cy('combine')
    assert redone['means']==cached['means'] and l.digest(f/'raw/linear.npy')==cached['hash']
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
