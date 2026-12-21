"""Require a clean lease and all three fixed seeds in every arm. No public ratio."""
from score17 import *
from r1verify import group
d=r/'lazyPhone/library'
label='lazyPhone'
owner=q[label]['owner']
assert good[owner]==label
c=read(d/'cycles/record.json')
job(d/'cycles',owner)
assert c['clean'] and c['owner']==owner and c['row']['version']=='02f0899d78e3'
assert c['cap']==256 and c['row']['device']=='METAL' and c['row']['denoise_gpu']
assert med(c['row']['measured_ms'])==c['row']['warm_ms'] and len(c['row']['measured_ms'])==3
table_raw={a[0]:a[2] for a in csv.reader((r/'intermediates.csv').open()) if len(a)==3}
def raw(folder,z):
    key=folder/f"phone_dark_{z['cap']}spp.f32"
    assert table_raw[str(key.relative_to(r))]==z['raw'] and sha(Path(z['row']['png']))==z['display']
raw(d/'cycles',c)
items=[]
for tag,stage,active in [('original','clock',0),('parentOff','speedFc',0),('lazyOff','lazy',0),('parentOn','speedFc',1),('lazyOn','lazy',1)]:
    meta=read(r/'builds'/(stage+'.json'))
    for seed in (365,2027,7919):
        folder=d/f'{tag}-144-{seed}'
        req=job(folder,owner,meta['tree'],meta['sha256']['gpu_bench'])
        z=read(folder/'record.json')
        y=z['row'];flags=z['flags']
        raw(folder,z)
        log=(folder/'run.log').read_text()
        assert ('nb: specialized directional BSDF' in log)==bool(active)
        assert 'nb: tracking camera-visible emitters' not in log
        if stage=='lazy':assert ('extras=true' in log)==bool(active)
        assert z['head']==meta['tree'] and req['flags']==flags and z['owner']==owner and z['clean']
        assert flags['NB_STILL_SPECIALIZE']==active and flags['NB_RENDER_CORE']==flags['NB_CORE_TRACE']==0
        assert flags['NB_ADAPTIVE_MIN']==1 and flags['NB_ADAPTIVE']==.017
        assert z['scene']==c['scene']=='phone_dark' and z['reference']==c['reference']
        assert (z['cap'],z['seed'],y['device'],y['denoiser'])==(144,seed,'metal','oidn-quality-metal')
        assert med(y['steps']['ms'])==y['warm_ms'] and len(y['steps']['ms'])==3
        assert (y['steps']['cap'],y['steps']['seed'])==(144,seed)
        items.append(dict(tag=tag,seed=seed,stage=stage,owner=owner,tree=z['head'],binary=req['program'],
            source=z['input'],ref=z['reference'],raw=z['raw'],active=active,actual=y['avg_spp'],clock=y['steps']['ms'],
            ms=y['warm_ms'],trace=y['trace_ms'],oidn=y['denoise_ms'],control=c['row']['measured_ms'],c_raw=c['raw'],
            noise=z['linear']['noise_pct'],bias=z['linear']['bias_pct'],channel=z['linear']['worst_pct'],
            c_noise=c['linear']['noise_pct'],c_bias=c['linear']['bias_pct'],c_channel=c['linear']['worst_pct'],
            pass_gate=matches(z['linear'],c['linear'])))
assert len(items)==15 and len({z['source'] for z in items})==1
write(items,r/'lazy-pairs.json')
rows=[]
for name in dict.fromkeys(z['tag'] for z in items):
    sample=[z for z in items if z['tag']==name]
    row={k:med(z[k] for z in sample) for k in ('ms','trace','oidn','actual')}
    row.update(tag=name,span=max(max(z['clock'])-min(z['clock']) for z in sample),worst_noise=max(z['noise'] for z in sample),
        pass_count=sum(z['pass_gate'] for z in sample))
    rows.append(row)
    print(name,*[round(row[k],3) for k in ['ms','trace','oidn','actual','span','worst_noise','pass_count']])
table(rows,r/'lazy-summary.csv')
for a,b in [('original','lazyOff'),('parentOff','lazyOff'),('parentOn','lazyOn')]:
    x=[z for z in items if z['tag']==a];y=[z for z in items if z['tag']==b]
    print(a,b,[round(j['ms']-i['ms'],2) for i,j in zip(x,y)],sum(i['raw']==j['raw'] for i,j in zip(x,y)))
