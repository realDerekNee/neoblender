"""Authenticate adjacent builds on the same ticket. Keep all failures and all seeds."""
import math,csv,json,struct,statistics as stats
from pathlib import Path
from dispatch20 import audit_dispatch
r=Path(__file__).resolve().parent
def read(f):return json.loads(f.read_bytes())
def f32(x):return struct.pack('<f',x)
def physical(pt):
    assert math.isclose(max(map(abs,pt['rgb_pct'])),pt['worst_pct'],abs_tol=1.e-6)
    return pt['noise_pct']>=0 and abs(pt['bias_pct'])<=2 and pt['worst_pct']<=3
def save(k,arr):
    if not arr:return
    with (r/k).open('w') as stream:
        wr=csv.DictWriter(stream,fieldnames=list(arr[0]),lineterminator='\n')
        wr.writeheader();wr.writerows(arr)
ctl='max_bounces diffuse_bounces glossy_bounces transmission_bounces transparent_max_bounces volume_bounces blur_glossy filter_width sample_clamp_direct sample_clamp_indirect caustics_reflective caustics_refractive'.split()
leases={x['label']:x for x in csv.DictReader((r/'incidents.csv').open())}
ids={x['name']:x['tree'] for x in csv.DictReader((r/'stages.csv').open())}
pairs=[];data=[]
for key in ('monster','classroom'):
    for block,order in read(r/'real-order.json').items():
        label=key+block
        if label not in leases or int(leases[label]['rc']):continue
        d=r/'evidence'/label
        owner=leases[label]['ticket']
        ref=read(d/'reference-1.json')
        assert ref==read(d/'reference-2.json') and len(set(ref['hashes']))==2
        assert read(d/'manifest.json')['owner']==owner and read(d/'idle.json')['ok']
        grouped={a:[] for a in order}
        for num,seed in enumerate((17431,7927),1):
            c=read(d/f'cycles{num}/result.json')['result']
            st=c['transport']
            assert st['backend']=='GPU' and len(st['devices'])==1 and 'Apple M4 Pro' in st['devices'][0]
            assert c['version']==ref['version']=='02f0899d78e3'
            cy,=c['rows']
            assert cy['spp']==32 and cy['seed']==seed and len(cy['ms'])==3
            if key=='classroom':
                assert read(d/f'cycles{num}/native-tiles.json')['actual']==[[a,256,32,seed] for a in ('start','done')]*3
            for arm in order:
                a=read(d/f'quality-{num}-{arm}.json')
                bp=read(r/f'builds/{arm}.json')
                assert a['arm_order']==(order if num==1 else order[::-1])
                assert a['stage']==arm and a['source']['sha256']==ref['source'] and a['tree']==ids[arm]==bp['tree']
                assert a['binary']==bp['sha256']['instanced'] and a['owner']==owner
                assert a['seed']==seed and a['reference']==ref['target']
                assert a['cy_raw']==cy['rgb_sha256'] and a['cy_ms']==cy['ms']
                head=d/f'post{num}-{arm}'
                p=read(head/'result.json')['result']
                req=read(head/'request.json')
                assert req['head']==a['tree'] and req['owner']==owner and req['exclusive_preflight']
                assert all(str(req['flags'][k])=='0' for k in ('NB_STILL_EXACT_GUIDES','HB_STILL_EXACT_GUIDES'))
                assert p['version']==c['version'] and p['configured']==p['project_device']==c['configured']
                assert p['rows'][-1]['sha']==a['neo_raw'] and [z['ms'] for z in p['rows']]==a['ms']
                assert len(a['ms'])==3 and min(a['ms']+a['cy_ms'])>0
                t=p['trace']
                assert t['spp']==12 and t['seed']==seed and t['metal_rt'] and t['denoiser']=='metal_oidn' and t['denoise_guides']
                assert [f32(v) for z in t['effective_controls'] for v in z]==[f32(st[k]) for k in ctl]
                trail=audit_dispatch(t)
                assert trail==read(head/'receipt-0.json')
                n,cq=a['neo'],a['cycles']
                ok=physical(n) and physical(cq) and n['noise_pct']<=cq['noise_pct']
                assert ok==a['quality']
                data.append(dict(scene=key,ticket=owner,block=block,stage=arm,tree=a['tree'],seed=seed,
                    cy_ms=a['cy_warm'],neo_ms=a['warm'],noise=n['noise_pct'],cy_noise=cq['noise_pct'],bias=n['bias_pct'],
                    worst=n['worst_pct'],passes=ok,peak_ms=max(t['submission_ms']),stages=t['stages'],submissions=sum(u['submissions'] for u in trail),
                    output=a['neo_raw'],reference=a['reference']))
                grouped[arm].append(a)
        med=lambda a:stats.median(t for x in grouped[a] for t in x['ms'][1:])
        for u,v in zip(order,order[1:]):
            vals=list(zip(grouped[u],grouped[v]))
            assert all(a['cycles']==b['cycles'] for a,b in vals)
            pairs.append(dict(scene=key,ticket=owner,block=block,parent=u,stage=v,parent_ms=med(u),child_ms=med(v),
                         delta_ms=med(v)-med(u),same=sum(a['neo_raw']==b['neo_raw'] for a,b in vals),
                         passed=sum(b['quality'] for a,b in vals),parent_passed=sum(a['quality'] for a,b in vals),
                         max_noise_change=max(b['neo']['noise_pct']-a['neo']['noise_pct'] for a,b in vals),
                         max_bias_change=max(abs(b['neo']['bias_pct'])-abs(a['neo']['bias_pct']) for a,b in vals)))
        print(label,owner,len(grouped),round(med(order[0]),2),round(med(order[-1]),2))
save('real-stages.csv',data)
save('real-pairs.csv',pairs)
