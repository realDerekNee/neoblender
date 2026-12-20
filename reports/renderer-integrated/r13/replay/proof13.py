"""Recheck every selected live receipt and every saved array. Fail closed on missing evidence."""
import csv,json,math,sys,statistics,datetime,re
import lane13 as l
import equal_noise as e
from scene_profile import require_saved,require_parts
from pathlib import Path
out=l.o
def dump(p,rows):
    if not rows:return
    with (out/p).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n');w.writeheader();w.writerows(rows)
def lease(action):
    lines=(out/'queue.log').read_text().splitlines()
    f=out/f'lease-{action}.json'
    if not f.exists():return None
    a=l.read(f)
    assert a['head']==l.head and a['scene']==action
    pid=a['owner']
    def dt(text):return datetime.datetime.strptime(text.split(' PST ')[0]+' '+text.split(' PST ')[1][:4],'%a %b %d %H:%M:%S %Y')
    hits=[dt(x) for x in lines if x.endswith(f" {action} {pid}") and (' TAKE ' in x or ' END ' in x)]
    assert 1<=len(hits)<=2
    if len(hits)==1:return None
    assert 0<(hits[1]-hits[0]).total_seconds()<570
    return a
def verify_job(folder,lease):
    msg=(folder/'run.log').read_text()
    req=l.read(folder/'request.json')
    assert req['owner']==lease['owner'] and req['head']==lease['head']==l.head
    assert req['exclusive_preflight']==lease['exclusive']
    assert l.digest(req['command'][0])==req['program']
    assert ' lock '+lease['owner']+' ' in msg and ' end '+lease['owner']+' 0' in msg
    assert not re.search('(?mi)^DISCARD|GPU Hang|kIOGPU|MTLCommandBufferError|CPU fallback|Metal retry',msg)
    return req,msg
def confirm(s,r,ref,lease):
    assert r['head']==lease['head']==l.head and r['owner']==lease['owner'] and r['clean']==lease['exclusive']
    assert r['scene']==s and r['reference']==l.digest(ref)
    return r
def replay(r,raw,common):
    assert r['raw']==l.digest(raw)
    a=e.score(e.load(raw,common.shape),common)
    for key in ('bias_pct','worst_pct','nrmse_pct','noise_pct'):
        assert math.isclose(a[key],r['linear'][key],rel_tol=0,abs_tol=2e-8),(key,a[key],r['linear'][key])
    for v,k in zip(a['rgb_pct'],r['linear']['rgb_pct'],strict=True):assert abs(v-k)<1e-8
    r['linear']=a
def one(s,action,rows,seeds):
    cy,=[r for r in rows if r['tag']=='cycles']
    groups={}
    details=[];found=[]
    for r in rows:
        q=r['linear']
        t=r['row']
        details.append(dict(scene=s,ticket=action,owner=r['owner'],clean=r['clean'],tag=r['tag'],seed=r['seed'],cap=r['cap'],
            avg_spp=t.get('avg_spp'),ms=t['warm_ms'],trace=t.get('trace_ms'),denoise=t.get('denoise_ms'),noise_pct=q['noise_pct'],
            bias_pct=q['bias_pct'],worst_pct=q['worst_pct'],nrmse_pct=q['nrmse_pct'],rgb_pct=q['rgb_pct'],display_psnr=r['image']['psnr'],
            noise_ok=q['noise_pct']<=cy['linear']['noise_pct'],energy_ok=e.valid_energy(q),
            ref=r['reference'],raw=r['raw'],head=r['head']))
        if r['tag'] in ('cycles','control') or r['tag'].startswith('diag-'):continue
        groups.setdefault((r['tag'],r['cap']),[]).append(r)
    for (tag,cap),group in groups.items():
        ms=e.time_of(group,seeds,cy)
        if ms:
            found.append((ms,tag,cap,group))
    dump(action+'-trials.csv',details)
    if not found:return None
    ms,tag,cap,group=min(found,key=lambda x:x[0])
    return dict(scene=s,tag=tag,cap=cap,owner=cy['owner'],cycles_ms=cy['row']['warm_ms'],neo_ms=ms,head=l.head,
        cy_noise=cy['linear']['noise_pct'],neo_noise=max(r['linear']['noise_pct'] for r in group),
        neo_bias=max(abs(r['linear']['bias_pct']) for r in group),neo_worst=max(r['linear']['worst_pct'] for r in group),
        cy_bias=cy['linear']['bias_pct'],cy_worst=cy['linear']['worst_pct'],evidence=action+'-trials.csv',seeds=list(seeds))
def still(s,action,a,*,visual=None):
    folder=out/'stills'/(s+'-qualify' if action=='optical' else s+'-next' if action=='direction' else s+'-fine' if action=='phonefine' else s)
    ref=l.reference(s)
    src=l.from_file(out,s)
    common=e.load(ref/'common.npy')
    rows=[]
    for path in sorted(folder.glob('*/record.json')):
        r=confirm(s,l.read(path),ref/'common.npy',a)
        t=r['row']
        request,log=verify_job(path.parent,a)
        assert (t['w'],t['h'])==(1280,720) and l.digest(t['png'])==r['display']
        cap=r['cap']
        if r['tag']=='cycles':
            assert t['sample_cap']==cap and src['sha256']==r['input']
            assert t['transport']==l.read(ref/'receipt.json')['row']['transport']
            l.check(t['transport'],src)
            assert t['blender']==src['blender'] and t['version']=='02f0899d78e3' and t['device']=='METAL' and t['adaptive']
            assert t['gpus']==['Apple M4 Pro (GPU - 20 cores)'] and t['denoise_gpu']
            hot=t['measured_ms']
        else:
            assert r['input']==l.digest(request['command'][2])==l.digest(l.report/'round1/scenes'/f'{s}.nb')
            assert t['device']=='metal' and t['steps']['seed']==r['seed'] and t['spp']==cap
            assert request['flags']==r['flags'] and request['program']==l.digest(l.binary)
            if r['tag']!='control' and not r['tag'].startswith('diag-'):
                l.require_effective(log,src)
                assert r['flags']['NB_SCENE_TRANSPORT']==l.flag(src) and t['denoiser']=='oidn-quality-metal'
                assert str(r['flags']['NB_PHYSICS_REFERENCE'])=='0' and r['flags'].get('NB_CORE_NET')!='joint'
                assert float(r['flags']['NB_ADAPTIVE'])>0
            hot=t['steps']['ms']
        assert len(hot)==3 and t['warm_ms']==statistics.median(hot) and min(hot)>0
        replay(r,path.parent/f'{s}_{cap}spp.f32',common)
        rows.append(r)
    if not any(r['tag']=='cycles' for r in rows):return None
    if visual is not None:
        assert s=='perfume_glass'
        rows=visual(rows)
    return one(s,action,rows,(365,2027,7919))
def real(s,a,*,delivery=False):
    d=out/'production'/s
    receipts=l.read(d/'receipt.json')
    src=l.from_file(out,s)
    assert l.digest(src['path'])==receipts['source']==src['sha256']
    assert receipts['cross_db']>40 and receipts['linear']==l.digest(d/'common.npy')
    previous=l.root/'target/production'/s/'int11'
    require_parts(src,previous,receipts['row'])
    assert all(l.digest(previous/f)==h for f,h in receipts['files'].items())
    common=e.load(d/'common.npy')
    rows=[]
    evidence=d/'complete' if delivery or a['scene'].endswith('full') else d
    if (evidence/'capture.json').is_file() and (delivery or a['scene'].endswith('full')):
        capture=l.read(evidence/'capture.json')
        verify_job(evidence/'capture_scene',a)
        maps=l.read(evidence/'material-maps.json')
        assert all(f'map{k}.png' in maps['files'] for k in maps['referenced'])
        source=l.root/'target/production'/s/('int13delivery' if delivery else 'int13complete')
        assert capture['input']==receipts['source']
        assert all(l.digest(source/k)==capture['files'][k]==h for k,h in maps['files'].items())
    for p in sorted(evidence.glob('*/record.json')):
        r=confirm(s,l.read(p),d/'common.npy',a)
        req,text=verify_job(p.parent,a)
        t=r['row'];require_saved(src,t)
        assert r['input']==receipts['source'] and t['seeds']==[42,42,42] and t['seed'] not in receipts['row']['seeds']
        assert statistics.median(t['ms'][1:])==t['warm_ms'] and t['capture_linear']
        assert t['device']==(['Apple M4 Pro (GPU - 20 cores)'] if r['tag']=='cycles' else 'metal')
        assert l.digest(p.parent/(t['tag']+'.png'))==r['display']
        replay(r,p.parent/(t['tag']+'.f32'),common);rows.append(r)
    if not any(r['tag']=='cycles' for r in rows):return None
    if any(r['tag']=='neo' for r in rows):
        assert (evidence/'capture.json').is_file()
    return one(s,a['scene'],rows,(42,))
def certified(action,s,a):
    import extra_proof13
    if s in ('classroom','monster'):return real(s,a)
    if s in ('phone_dark','speaker_light','perfume_glass'):
        return still(s,action,a)
    verify=extra_proof13.large if s in ('spring','junk') else extra_proof13.media
    rows,seeds=verify(s,a,verify_job)
    return one(s,action,rows,seeds) if rows else None

if __name__=='__main__':
    import traceback
    import frozen13
    if not __debug__:raise RuntimeError('validation must use assertions')
    frozen13.verify()
    passed={}
    excluded={}
    for action,s in [('phone','phone_dark'),('optical','phone_dark'),('direction','phone_dark'),('phonefine','phone_dark'),('perfume','perfume_glass'),('speakerfinal','speaker_light'),
                     ('monster','monster'),('monsterfull','monster'),('classroomfull','classroom'),('spring','spring'),('junk','junk'),('junkplain','junk'),('volume','volume'),('water','water')]:
        try:
            a=lease(action)
            if not a:continue
            p=certified(action,s,a)
            if p and s=='perfume_glass':
                # Never promote a purely numerical result through a missing visual check.
                review=l.read(out/'perfume/review.json')
                files={f"paired-{p['tag']}-{p['cap']}-{seed}.png" for seed in p['seeds']}
                assert review['head']==l.head and review['owner']==p['owner']
                assert set(review['evidence'])==files
                assert all(l.digest(out/'perfume'/k)==v for k,v in review['evidence'].items())
                if not (review.get('passed') is True and review.get('scale')==2
                        and all(review['areas'].get(k) is True for k in ['dark','right','reflection'])):
                    l.write(p,out/'perfume/numeric-only.json')
                    print(action,'200% rejected')
                    continue
                p['detail_200pct']=True
            if p and not any(line.endswith(f" RETURN {action} 0") for line in (out/'queue.log').read_text().splitlines()):
                print(action,'unsuccessful or incomplete ticket')
                continue
            print(action,'exclusive',a['exclusive'],'pass',p and round(p['cycles_ms']/p['neo_ms'],5))
            if p:
                assert s not in passed, 'ambiguous recipe'
                passed[s]=p
        except Exception as err:
            excluded[action]=traceback.format_exc()
            print('EXCLUDED',action,excluded[action][-420:])
    l.write(passed,out/'verified.json')
    l.write(excluded,out/'verification-errors.json')
    if excluded:sys.exit(1)
