"""Keep both measured hot frames of the element tests. Do not combine distinct tickets."""
from score17 import *
def gather():
    rows=[]
    for owner,label in good.items():
        for key in ('water','volume'):
            d=r/label/key
            if not (d/'reference.json').exists():continue
            ref=read(d/'reference.json')
            cs=ref['cycles']
            if key=='water':
                raw=read(d/'cycles/raw.json')
                assert raw['device']=='metal' and raw['seed']==42 and raw['spp']==8192 and not raw['adaptive']
                assert raw['version']=='02f0899d78e3' and len(raw['ms'])==3 and raw['warm_ms']==max(raw['ms'][1:])
                assert ref['ms']==raw['warm_ms'] and ref['reference']==sha(d/'raw/linear.npy')
                cy=med(raw['ms'][1:])
                if label=='waterPair':
                    proof=read(d/'reference-proof.json')
                    assert proof['hash']==ref['reference'] and proof['means']==read(d/'raw/combine.json')['means']
                    assert len(proof['inputs'])==4 and all(sha(d/'raw'/f"chunk_{int(a['stage'][5:]):06}_2048.exr")==a['digest'] for a in proof['inputs'])
                    for stage in ('raw','combine'):job(d/('job-'+stage),owner)
                else:
                    for stage in ['raw','chunk0','chunk2048','chunk4096','chunk6144','combine']:job(d/('job-'+stage),owner)
                seeds=[171,353,7919]
            else:
                assert key=='volume'
                ctrl=read(d/'cycles/rows.json')
                assert len(ctrl)==len(set(z['linear'] for z in ctrl))==4
                for i,x in enumerate(ctrl):
                    job(d/'cycles'/f'part{i}',owner)
                    assert x['version']=='02f0899d78e3' and x['seed']==17431+7919*i and x['ms']>0
                    assert len(x['device'])==1 and 'Apple M4 Pro' in x['device'][0]
                cy=sum(z['ms'] for z in ctrl)
                assert cy==ref['ms']
                proof=read(d/'ref-proof.json')
                assert len(set(proof['files']))==8 and proof['ref']==ref['reference']
                seeds=[42]
            for tag in trees:
                f=d/tag
                if not (f/'quality.json').exists():continue
                z=read(f/'quality.json')
                assert z['head']==trees[tag] and z['owner']==owner and z['clean'] and z['cycles']==cs and z['reference']==ref['reference']
                samples=z['rows'] if key=='water' else [dict(seed=z['seed'],ms=z['ms'],linear=z['neo'])]
                if [v['seed'] for v in samples]!=seeds:continue
                for a in samples:
                    n=a['linear']
                    loc=f/('neo-'+str(a['seed']))
                    req=job(loc,owner,trees[tag],build(tag,'gpu_bench'))
                    assert req['flags']['NB_WAVEFRONT']==1 and req['flags']['NB_RENDER_CORE']==0
                    if key=='volume':
                        log=(loc/'run.log').read_text()
                        assert req['flags']['NB_DEBUG']==1 and 'metal wf ' in log and 'vol true' in log
                        assert not any(k in req['flags'] for k in ('NB_CLAMP_INDIRECT','NB_PHYSICS_UNCLAMPED'))
                    j=read(loc/'result.json')
                    assert j['clean'] and j['head']==trees[tag] and j['owner']==owner
                    assert j['row']['device']=='metal' and j['hot']['seed']==a['seed']
                    assert a['ms']==max(j['hot']['ms']) and len(j['hot']['ms'])==2 and min(j['hot']['ms'])>0
                    assert j['row']['spp']==(256 if key=='water' else 640)
                    rows.append(dict(scene=key,label=label,owner=owner,stage=tag,seed=a['seed'],ms=med(j['hot']['ms']),
                           c_ms=cy,legacy_upper=a['ms'],legacy_c=ref['ms'],span=max(j['hot']['ms'])-min(j['hot']['ms']),
                           noise=n['noise_pct'],c_noise=cs['noise_pct'],bias=n['bias_pct'],worst=n['worst_pct'],
                           c_bias=cs['bias_pct'],c_worst=cs['worst_pct'],numeric=matches(n,cs),ref=ref['reference'],
                           output=j['raw'],tree=z['head']))
    return rows
if __name__=='__main__':
    data=gather()
    if data:table(data,r/'elements.csv')
    print('element pairs',len(data))
    for z in data:
        if z['stage']=='aux':print(z['scene'],z['seed'],z['numeric'],*[round(z[k],4) for k in ('ms','c_ms','noise','c_noise','bias','worst')])
