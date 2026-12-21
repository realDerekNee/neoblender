"""Recheck every clean stage and seed. Failed tickets appear only in the FIFO/failure ledger."""
from receipts16 import *
import statistics as st
evidence=[]
def build(name,program):return read(r/'builds'/(name+'.json'))['sha256'][program]
def record(label,name,engine,seed,cap,spp,hot,ms,cms,n,c,frame,ref,aux=None):
    owner=q[label]['owner']
    assert good[owner]==label and len(hot)>=2 and min(hot)>0 and ms>0
    assert not c or cms>0
    assert all(x==x and abs(x)<1e8 for x in n['rgb_pct'])
    evidence.append(dict(scene=label,stage=name,owner=owner,tree=trees[name],engine=engine,seed=seed,
        cap=cap,spp=spp,hot_ms='|'.join(map(str,hot)),ms=ms,cy_ms=cms,
        noise=n['noise_pct'],bias=n['bias_pct'],channel=n['worst_pct'],cy_noise=c and c['noise_pct'],
        cy_bias=c and c['bias_pct'],cy_channel=c and c['worst_pct'],linear_ok=int(bool(c and qualified(n,c))),
        frame_sha=frame,ref_sha=ref,**(aux or dict(trace='',denoise=''))))
def products(label):
    base=r/label
    c=read(base/'cycles/record.json')
    assert c['clean'] and good[c['owner']]==label and c['row']['device']=='METAL' and c['row']['gpus']==['Apple M4 Pro (GPU - 20 cores)']
    job(base/'cycles',c['owner'])
    for name in trees:
        records=[read(f) for f in base.glob(name+'-*/record.json') if f.parent.name.rsplit('-',2)[0]==name]
        if not records:continue
        assert sorted(x['seed'] for x in records)==[365,2027,7919]
        for a in sorted(records,key=lambda x:x['seed']):
            assert a['clean'] and a['owner']==c['owner'] and a['head']==trees[name] and a['tag']==name
            assert a['reference']==c['reference'] and a['scene']==c['scene']
            f=base/f"{name}-{a['cap']}-{a['seed']}"
            m=job(f,a['owner'],a['head'],build(name,'gpu_bench'))
            assert str(m['flags']['NB_RENDER_CORE'])=='0' and str(m['flags']['NB_CORE_TRACE'])=='0'
            if label=='perfumeRam':
                assert str(m['flags']['NB_GUIDE_COMPACT'])=='0' and a['cap']==240
            row=a['row']
            assert row['device']=='metal' and row['denoiser']=='oidn-quality-metal'
            record(label,name,'gpu_bench',a['seed'],a['cap'],row['avg_spp'],row['steps']['ms'],
              row['warm_ms'],c['row']['warm_ms'],a['linear'],c['linear'],a['raw'],c['reference'],
              dict(trace=row.get('trace_ms'),denoise=row.get('denoise_ms')))
def element(label,kind):
    d=r/label/kind
    ref=read(d/'reference.json')
    for name in trees:
        file=d/name/'quality.json'
        if not file.exists():continue
        z=read(file)
        assert z['clean'] and z['head']==trees[name] and good[z['owner']]==label
        assert z['cycles']==ref['cycles'] and z['reference']==ref['reference'] and z['cy_ms']==ref['ms']
        rows=z['rows'] if kind=='water' else [dict(seed=z['seed'],ms=z['ms'],linear=z['neo'])]
        assert [x['seed'] for x in rows]==([171,353,7919] if kind=='water' else [42])
        for x in rows:
            f=d/name/('neo-'+str(x['seed']))
            job(f,z['owner'],z['head'],build(name,'gpu_bench'))
            res=read(f/'result.json')
            assert res['clean'] and res['head']==z['head'] and res['owner']==z['owner']
            t=res['row']
            assert t['warm_ms']==x['ms'] and t['device']=='metal' and t['denoiser']=='oidn-quality-metal'
            record(label,name,'gpu_bench',x['seed'],t['spp'],'',res['hot']['ms'],x['ms'],z['cy_ms'],
              x['linear'],z['cycles'],res['raw'],z['reference'],dict(trace=t['trace_ms'],denoise=t['denoise_ms']))
def project(label):
    d=r/label
    ref=read(d/'reference.json')
    for name in trees:
        f=d/name
        if not (f/'quality.json').exists():continue
        a=read(f/'quality.json')
        z=a['pair']
        assert z['clean'] and z['head']==trees[name] and good[z['owner']]==label
        assert z['cap']==12 and z['seed']==17431 and a['cycles']==ref['cycles']
        engine=z['backend']
        job(f/'trace',z['owner'],z['head'],build(name,engine))
        assert read(f/'export.json')['tree']==z['head']
        if engine=='instanced':
            job(f/'post',z['owner'],z['head'])
            frame=read(f/'post/result.json')['result']['rows'][2]['sha']
        else:frame=read(f/'post/proof.json')['sha']
        if label in ('springNative','springBuffer'):
            assert a['diagnostic_only'] and not a['passes'] and z['cy_ms'] is None and a['cycles'] is None
            c=None
        else:
            c=st.median(z['cy_ms'][1:])
            assert qualified(a['neo'],a['cycles'])==a['passes']
        trace=read(f/'trace/result.json')['result']
        extra=dict(trace=st.median(trace['trace_ms'][1:]),denoise=st.median(trace['denoise_ms'][1:])) if engine=='production' else dict(trace=st.median(trace['ms'][1:]),denoise=None)
        record(label,name,engine,z['seed'],12,12,z['ms'][1:],st.median(z['ms'][1:]),c,
               a['neo'],a['cycles'],frame,ref['ref'],extra)
def collect():
    for label in good.values():
        if label in ('phone','speaker','perfumeRam'):products(label)
        elif label in ('water','volume','volumeSeries','volumeLater'):element(label,'water' if label=='water' else 'volume')
        elif label in ('monster','monsterAll','monsterPanel','classroom','junk','springNative','springBuffer','springPair'):project(label)
    table(evidence,r/'still-seeds.csv')
    totals=[]
    for label in dict.fromkeys(x['scene'] for x in evidence):
        lookup={}
        for name in trees:
            rows=[x for x in evidence if (x['scene'],x['stage'])==(label,name)]
            if not rows:continue
            def spread(v):return max(v)-min(v)
            a=rows[0]
            assert len(set(x['ref_sha'] for x in rows))==1
            v=dict(scene=label,stage=name,cy_ms=a['cy_ms'],neo_ms=st.median(x['ms'] for x in rows),
                   hot_span=spread([float(y) for x in rows for y in x['hot_ms'].split('|')]),
                   n=sum(x['linear_ok'] for x in rows),seeds=len(rows),cy_noise=a['cy_noise'])
            for k in ('noise','bias','channel'):
                vals=[abs(x[k]) for x in rows]
                v[k]=max(vals);v[k+'_span']=spread(vals)
            v['parent']=prev=parents.get(name)
            v.update(delta_ms=None,slow=None,degraded=None)
            if prev in lookup:
                b=lookup[prev]
                v['delta_ms']=v['neo_ms']-b['neo_ms']
                v['slow']=int(v['delta_ms']>max(b['hot_span'],v['hot_span']))
                if a['cy_ms']:
                    v['degraded']=int(v['n']<len(rows) or any(v[k]-b[k]>max(b[k+'_span'],v[k+'_span']) for k in ('noise','bias','channel')))
            lookup[name]=v;totals.append(v)
        print(label,len(lookup),'base',[(round(z['neo_ms'],1),z['n'],round(z['noise'],4)) for key,z in lookup.items() if key=='base'])
    table(totals,r/'still-gates.csv')
if __name__=='__main__':collect()
