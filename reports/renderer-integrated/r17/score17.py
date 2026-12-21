"""Independently account every complete ticket before publishing any wall ratios."""
from receipts17 import *
import statistics as stats,math
med=stats.median
def build(tag,engine):return read(r/'builds'/(tag+'.json'))['sha256'][engine]
def valid(a):
    return (math.isfinite(a['noise_pct']) and a['noise_pct']>=0 and len(a['rgb_pct'])==3 and
        math.isclose(max(map(abs,a['rgb_pct'])),a['worst_pct']) and
        all(abs(v)<=3 for v in a['rgb_pct']) and abs(a['bias_pct'])<=2)
def matches(n,c):
    return valid(n) and valid(c) and qualified(n,c)
def mad(x):return med([abs(t-med(x)) for t in x])
raws=[]
def product(label):
    folder=r/label
    owner=q[label]['owner']
    assert good[owner]==label
    cf=folder/'cycles'
    cy=read(cf/'record.json')
    job(cf,owner)
    c=cy['row']
    assert cy['owner']==owner and cy['clean'] and c['device']=='METAL' and c['denoise_gpu']
    assert len(c['measured_ms'])==3 and med(c['measured_ms'])==c['warm_ms']
    out={}
    for tag in trees:
        dirs=sorted(folder.glob(tag+'-*-*'))
        if not dirs:continue
        samples=[]
        for path in dirs:
            d=read(path/'record.json')
            a=d['row']
            req=job(path,owner,trees[tag],build(tag,'gpu_bench'))
            assert d['head']==trees[tag] and d['owner']==owner and d['tag']==tag and d['clean']
            assert d['scene']==cy['scene'] and d['reference']==cy['reference']
            assert req['flags']==d['flags'] and a['device']=='metal' and a['denoiser']=='oidn-quality-metal'
            assert d['flags']['NB_RENDER_CORE']==0 and d['flags']['NB_WAVEFRONT']==1
            hot,=[json.loads(x[10:]) for x in (path/'run.log').read_text().splitlines() if x.startswith('BENCH_HOT ')]
            assert d['seed']==hot['seed'] and d['cap']==hot['cap']==a['spp']
            assert len(hot['ms'])==3 and a['warm_ms']==med(hot['ms']) and min(hot['ms'])>0
            for raw in path.glob('*.f32'):assert sha(raw)==d['raw']
            note=read(path/'check.json')
            passed=matches(d['linear'],cy['linear'])
            assert note['pass_noise_bias']==passed
            samples.append(dict(scene=label,stage=tag,owner=owner,seed=d['seed'],cap=d['cap'],actual=a.get('avg_spp'),
                trace=med(hot['trace']),denoise=med(hot['denoise']),ms=med(hot['ms']),span=max(hot['ms'])-min(hot['ms']),
                c_ms=c['warm_ms'],noise=d['linear']['noise_pct'],c_noise=cy['linear']['noise_pct'],
                bias=d['linear']['bias_pct'],worst=d['linear']['worst_pct'],c_bias=cy['linear']['bias_pct'],
                c_worst=cy['linear']['worst_pct'],numeric=passed,output=d['raw'],tree=d['head'],ref=d['reference']))
        raws.extend(samples)
        if sorted(s['seed'] for s in samples)!=[365,2027,7919]:continue
        def vals(k):return [s[k] for s in samples]
        numeric=all(vals('numeric'))
        quality=numeric and cy['scene']!='perfume_glass'
        tm=med(vals('ms'))
        out[tag]=dict(scene=label,stage=tag,owner=owner,neo_ms=tm,c_ms=c['warm_ms'],
            median_seed_span_ms=max(vals('span')),avg_spp=med(vals('actual')) if all(vals('actual')) else None,
            trace_ms=med(vals('trace')),denoise_ms=med(vals('denoise')),noise=max(vals('noise')),
            spread=max(vals('noise'))-min(vals('noise')),c_noise=cy['linear']['noise_pct'],
            abs_bias=max(map(abs,vals('bias'))),worst=max(vals('worst')),numeric=numeric,
            ratio=c['warm_ms']/tm if quality else None)
        if tag in ('base','transmission','clock','directional','emit','aux'):
            d=out[tag]
            print(label,tag,*[round(d[k],4) if d[k] is not None else '-' for k in ('neo_ms','c_ms','noise','c_noise','abs_bias','worst','avg_spp','ratio')])
    return list(out.values())
if __name__=='__main__':
    items=[]
    for label in good.values():
        if (r/label/'cycles/record.json').exists():items.extend(product(label))
    if items:table(items,r/'products.csv')
    if raws:table(raws,r/'product-seeds.csv')
