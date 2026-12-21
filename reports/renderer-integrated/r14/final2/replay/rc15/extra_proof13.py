"""Read-only replay of still scenes with dedicated rendering paths."""
import hashlib
import json
import math
from statistics import median
import numpy as np
import lane13 as l
import equal_noise as e


def same(a,b):
    for k in ('noise_pct','nrmse_pct','bias_pct','worst_pct'):
        assert math.isclose(a[k],b[k],abs_tol=1e-8,rel_tol=0)
    np.testing.assert_allclose(a['rgb_pct'],b['rgb_pct'],atol=1e-8,rtol=0)


def result(lease,ref,raw,score,tag,seed,cap,ms,trace=None,denoise=None):
    assert ms>0 and math.isfinite(ms) and ref and raw
    return dict(linear=score,tag=tag,seed=seed,cap=cap,row=dict(warm_ms=ms,trace_ms=trace,
                denoise_ms=denoise),image=dict(psnr=None),raw=raw,reference=ref,scene=lease['scene'],
                owner=lease['owner'],clean=lease['exclusive'],head=lease['head'])


def combined_hash(rows):
    assert len(rows)==len(set(rows)) and rows
    return hashlib.sha256(''.join(rows).encode('ascii')).hexdigest()


def large(s,lease,verify,*,untuned=False):
    from delivery13 import BLIND,DEST
    from delivery_large13 import extra_caps,primary_cap
    root=l.o/'huge'/lease['scene']
    assert untuned==(s in BLIND)
    final=l.o==DEST
    if final and not (root/'route.json').is_file():return [],()
    mode=l.read(root/'route.json')['backend'] if final else 'instanced'
    primary=primary_cap(mode,final)
    caps=extra_caps(final,untuned,mode)
    allowed={'quality.json',*(f'quality-{cap}.json' for cap in caps)}
    assert not any(q.name not in allowed for q in root.glob('quality*.json'))
    rows,seeds=large_tier(s,lease,verify,primary,primary,untuned=untuned)
    if not rows:return rows,seeds
    for count in caps:
        if not (root/f'quality-{count}.json').exists():continue
        tier,group=large_tier(s,lease,verify,count,primary,untuned=untuned)
        assert group==seeds and tier[0]==rows[0] and len(tier)==2
        rows.append(tier[1])
    return rows,seeds

def large_tier(s,lease,verify,spp,primary,*,untuned=False):
    suffix='' if spp==primary else '-'+str(spp)
    assert spp==primary or (not untuned and spp==12 and primary==32)
    from delivery_large13 import source
    from delivery13 import BLIND
    assert (s in BLIND)==untuned
    d=l.o/'huge'/lease['scene']
    if not (d/('quality'+suffix+'.json')).exists():return [],()
    src,entry=source(l,s)
    proof=l.read(d/('quality'+suffix+'.json'))
    t=proof['pair']
    assert t==l.read(d/('timed'+suffix+'.json')) and t['scene']==s and t['head']==l.head
    assert t['owner']==lease['owner'] and t['clean']==lease['exclusive']
    assert t['source']==entry and t['seed']==17431 and t['cap']==spp
    mode=t.get('backend','instanced')
    if (d/'route.json').exists():
        from project_route15 import choose
        signed=l.read(d/'route.json')
        req,log=verify(d/'route',lease)
        info,=[json.loads(x[15:]) for x in log.splitlines() if x.startswith('PROJECT_INPUTS ')]
        assert req['program']==l.digest(l.blender) and str(src) in req['command']
        assert info==signed['features'] and choose(info)==mode==signed['backend'] and signed['source']==l.digest(src)
    else:
        assert l.o.name=='r14' and mode=='instanced' and not untuned and not t.get('backend')
    def data(tag):
        folder=d/(tag+suffix if tag in ('trace','post') else tag)
        req,log=verify(folder,lease)
        if tag=='trace':
            assert req['program']==l.digest(l.binary.parent/mode)
            if l.o.name=='final':
                from risk14 import project_guard
                project_guard(l.binary.parent,req['command'],dict(req['flags'],NB_BENCH_STOP_ON_RESET=1))
            if mode=='production':assert json.loads(req['command'][-1])['spp']==spp
            else:
                assert req['command'][2:]==[str(spp),'17431','3','trial']
        else:
            assert req['program']==l.digest(l.blender)
            if tag=='post':assert json.loads(req['command'][-1])['spp']==spp
        p=l.read(folder/'result.json')
        assert 'MEMORY_BYTES ' in log and p['peak'][0]<24*2**30 and p['peak'][1]<27*2**30
        assert p['peak'][0]>0
        z,=[json.loads(a[7:]) for a in log.splitlines() if a.startswith('RESULT ')]
        assert z==p['result']
        if tag in ('cycles','ref') and l.o.name=='final':
            from seed14 import verify as verify_seeds
            assert req['command'][-6:-2]==['-P','.integrate/rc15/seed14.py','-P','bench/huge/project.py']
            verify_seeds([json.loads(x.split(' ',1)[1]) for x in log.splitlines() if x.startswith('INTEGRATED_SEED_END ')],
                         json.loads(req['command'][-1]),z['transport'])
        if tag!='trace':assert str(src) in req['command'][-1] or str(src) in req['command']
        return z
    cy,n,cap,high=map(data,('cycles','trace','capture','ref'))
    assert high['version']==cy['version']=='02f0899d78e3'
    st=cy['transport']
    assert high['transport']==st and st['backend']=='GPU' and st['rt']=='ON' and len(st['devices'])==1
    assert 'Apple M4 Pro' in st['devices'][0]
    assert cy['configured']==cy['project_device']==high['configured']
    if 'backend' in t:assert all(info[k]==st[k] for k in ('compositor','camera','frame'))
    if s in ('monster','classroom'):
        from split14 import cross
        cross(s,st)
    assert not st['use_adaptive_sampling'] and not st['use_denoising']
    if mode=='production':
        from production14 import check
        digest,trace,denoise=check(l,d,lease,verify,st,t,suffix,data)
        ms=n['ms']
    else:
        assert mode=='instanced' and 'Apple M4 Pro' in n['device']
        post=data('post')
        digest=post['rows'][-1]['sha']
        trace=median(n['trace_ms'][1:]) if len(n['trace_ms'])==3 else None
        denoise=None
        assert n['metal_rt'] and n['cycles_directional'] and n['spp']==t['cap'] and n['seed']==17431
        assert cy['configured']==cy['project_device']==post['configured']==high['configured']
        assert all(post[k]==st[k] for k in ('view','look')) and st['res']==[n['width'],n['height']]
        if not st['compositor']:
            assert post['compositor'] is False and post['passes']==[0] and post['version']==cy['version']
            assert all(post[k]==st[k] for k in ('gamma','exposure','camera','frame'))
        control=l.read(d/'controls.json')
        assert cap['stats']==control['stats'] and control['frame']==st['frame']
        np.testing.assert_array_equal(np.asarray(n['effective_controls'],np.float32),np.asarray(control['expected'],np.float32))
        ms=[a+b+c['ms'] for a,b,c in zip(n['ms'],n['handoff_ms'],post['rows'],strict=True)]
    assert ms==t['ms'] and len(ms)==len(t['cy_ms'])==3 and min(*ms,*t['cy_ms'])>0
    assert len(cy['rows'])==1 and cy['rows'][0]['ms']==t['cy_ms']
    shape=(n['height'],n['width'],3)
    def rgb(file,digest):
        assert l.digest(file)==digest
        return e.load(file,shape)
    assert [(r['spp'],r['seed']) for r in high['rows']]==[(256,233),(256,9941)]
    hashes=[r['rgb_sha256'] for r in high['rows']]
    refhash=combined_hash(hashes)
    ref=sum(rgb(d/'ref'/f'256-{seed}.rgb',h) for seed,h in zip((233,9941),hashes))/2
    r=cy['rows'][0]
    assert (r['spp'],r['seed'])==(32,17431)
    c=e.score(rgb(d/'cycles/32-17431.rgb',r['rgb_sha256']),ref)
    a=e.score(rgb(d/('post'+suffix)/'2.rgb',digest),ref)
    same(c,proof['cycles']);same(a,proof['neo'])
    # Discard the first run for both sides. Both remaining complete frames include post.
    return [result(lease,refhash,r['rgb_sha256'],c,'cycles',17431,32,median(t['cy_ms'][1:])),
            result(lease,refhash,digest,a,mode,17431,t['cap'],median(ms[1:]),trace,denoise)],(17431,)


def media(s,lease,verify):
    d=l.o/s
    if not (d/'quality.json').exists():return [],()
    proof=l.read(d/'quality.json')
    assert proof['head']==l.head and proof['owner']==lease['owner'] and proof['clean']==lease['exclusive']
    src=l.from_file(l.o,s)
    if s=='volume':
        def stream(label,num,seed):
            data=l.read(d/label/'rows.json')
            assert len(data)==num
            sums=0.
            for i,r in enumerate(data):
                folder=d/label/f'part{i}'
                req,msg=verify(folder,lease)
                p=d/label/f'sample{i:03d}.npy'
                assert r['linear']==l.digest(p) and r['transport']==src
                assert r['version']=='02f0899d78e3' and r['seed']==seed+7919*i
                assert r['ms']>0 and len(r['device'])==1 and 'Apple M4 Pro' in r['device'][0]
                sums=sums+e.load(p,(1080,1920,3))
            return sums/num,sum(r['ms'] for r in data),combined_hash([r['linear'] for r in data])
        ref,_,refhash=stream('reference',8,117)
        cy,ms,raw=stream('cycles',4,17431)
        seed,cap,probes=17431,1024,(42,)
    else:
        assert l.digest(src['path'])==src['sha256']
        for stage in ['raw','chunk0','chunk2048','chunk4096','chunk6144','combine']:
            req,msg=verify(d/f'job-{stage}',lease)
            r=l.read(d/('cycles' if stage=='raw' else 'raw')/(stage+'.json'))
            l.check(r['transport'],src)
            assert r['device']=='metal' and r['seed']==(42 if stage=='raw' else 117)
            assert len(r['gpus'])==1 and 'Apple M4 Pro' in r['gpus'][0]
            if stage.startswith('chunk'):assert r['offset']==int(stage[5:]) and r['spp']==2048
            if stage=='raw':
                assert r['spp']==8192 and r['timing']=='direct-render' and len(r['ms'])==3 and min(r['ms'])>0
                assert r['version']=='02f0899d78e3' and not r['adaptive'] and r['denoiser']=='none'
                ms=max(r['ms'][1:])
        ref=e.load(d/'raw/linear.npy',(360,640,3))
        refhash=l.digest(d/'raw/linear.npy')
        cy=e.load(d/'cycles/water.f32',ref.shape)
        raw=l.digest(d/'cycles/water.f32')
        from risk14 import WATER_SEEDS
        seed,cap,probes=42,8192,WATER_SEEDS
    c=e.score(cy,ref)
    same(c,proof['cycles'])
    assert ms==proof['cy_ms']
    rows=[result(lease,refhash,raw,c,'cycles',seed,cap,ms)]
    for seed in probes:
        path=d/f'neo-{seed}'
        if not (path/'result.json').exists():continue
        req,msg=verify(path,lease)
        l.require_effective(msg,src)
        t=l.read(path/'result.json')
        assert t['owner']==lease['owner'] and t['head']==l.head and t['clean']==lease['exclusive']
        assert t['hot']['seed']==seed and t['row']['device']=='metal'
        l.require_metal_filter(req['flags'],t['row'])
        assert len(t['hot']['ms'])==2 and min(t['hot']['ms'])>0
        assert max(t['hot']['ms'])==t['row']['warm_ms']
        p,=path.glob('*.f32')
        assert l.digest(p)==t['raw']
        n=e.score(e.load(p,ref.shape),ref)
        if s=='water':
            from risk14 import water_guard
            assert req['program']==l.digest(l.binary) and req['command'][1]=='still'
            assert req['command'][3:7]==['640','360','256','3']
            assert t['hot']['cap']==t['row']['spp']==256
            water_guard(req['flags'],t['row']['spp'],seed)
            item,=[r for r in proof['rows'] if r['seed']==seed]
            same(n,item['linear'])
        else:same(n,proof['neo'])
        rows.append(result(lease,refhash,t['raw'],n,'transport',seed,t['hot']['cap'],t['row']['warm_ms'],
                           t['row'].get('trace_ms'),t['row'].get('denoise_ms')))
    return rows,probes
