"""Audit within-recipe changes between R14 final2 and R15. Never award a speed from these contrasts."""
from pathlib import Path
import csv,json,statistics as st
D=Path(__file__).resolve().parent
O=D.parents[1]/'r14/final2/final'
def read(p):return json.loads(p.read_text())
def rows(p):
    with p.open(newline='') as fp:return list(csv.DictReader(fp))
def write(name,rr):
    if not rr:return
    cols=list(dict.fromkeys(k for r in rr for k in r))
    with (D/name).open('w') as fp:
        out=csv.DictWriter(fp,fieldnames=cols,lineterminator='\n')
        out.writeheader();out.writerows(rr)
def spread(s):return max(s)-min(s)
def measured(folder,key,x):
    if key in ('water','volume'):
        return read(folder/key/('neo-'+x['seed'])/'result.json')['hot']['ms']
    if key in ('phone_dark','perfume_glass','speaker_light'):
        tag='-'.join(x[k] for k in ('tag','cap','seed'))
        return read(folder/'stills'/key/tag/'record.json')['row']['steps']['ms']
    sub=folder/'huge'/key
    t=read(sub/'timed.json')
    if str(t['cap'])!=x['cap']:t=read(sub/('timed-'+x['cap']+'.json'))
    assert (str(t['cap']),str(t['seed']))==(x['cap'],x['seed'])
    return t['ms'][1:]
def certified(folder,key,s):
    if s['certified']!='True':return []
    v=read(folder/'verified.json')[key]
    rr=rows(folder/v['evidence'])
    match=[x for x in rr if x['tag']==v['tag'] and int(x['cap'])==v['cap']]
    assert sorted(int(x['seed']) for x in match)==sorted(v['seeds'])
    assert all(x['head']==v['head']==s['head'] and x['owner']==s['owner'] and x['noise_ok']==x['energy_ok']==x['clean']=='True' for x in match)
    return match
def main():
    current=read(D/'registry.json');old=read(O/'registry.json')
    assert current['head'].startswith('730e21b4') and old['head'].startswith('9ef956ac')
    for k in ['suite','machine','blender']:assert current[k]==old[k]
    runs=[O,D]
    boards=[{x['scene']:x for x in rows(d/'summary.csv') if x['scene'] in current['suite']} for d in runs]
    result=[];frames=[];budget=[]
    for key in current['suite']:
        stats=[b[key] for b in boards]
        selected=[certified(folder,key,s) for folder,s in zip(runs,stats)]
        out=dict(scene=key,**{version+'_'+col:r[col] for version,r in zip(['R14F2','R15'],stats) for col in ('result','cycles_ms','neo_ms','ratio','head')})
        result.append(out)
        if selected[1]:
            approved=selected[1]
            ct,nt=(float(stats[1][field]) for field in ('cycles_ms','neo_ms'))
            target=ct/10
            def median(x):return st.median(float(y[x]) for y in approved) if all(y[x] for y in approved) else None
            trace=median('trace');denoise=median('denoise')
            budget.append(dict(scene=key,tag=approved[0]['tag'],cap=approved[0]['cap'],avg_spp=median('avg_spp'),cycles_ms=ct,neo_ms=nt,trace_ms=trace,denoise_ms=denoise,trace_pct=100*trace/nt if trace else None,target_ms=target,excess_ms=nt-target,trace_excess_ms=(trace-target if trace else None)))
        for folder,group in zip(runs,selected):
            for x in group:
                times=measured(folder,key,x)
                assert len(times)>=2 and min(times)>0 and abs(st.median(times)-float(x['ms']))<0.01,(key,times,x['ms'])
                frames.append(dict(scene=key,tag=x['tag'],cap=x['cap'],seed=x['seed'],head=x['head'],hot_ms=json.dumps(times),median_ms=st.median(times),span_ms=spread(times)))
        if not all(selected):out['review']='no certified pair';continue
        if len({tuple(sorted((x['tag'],x['cap'],x['seed']) for x in g)) for g in selected})!=1:
            out['review']='different certified recipe';continue
        med=[st.median(float(row['ms']) for row in g) for g in selected]
        spans=[max(spread(measured(folder,key,x)) for x in g) for folder,g in zip(runs,selected)]
        obs=[]
        out.update(delta_ms=med[1]-med[0],max_span_ms=max(spans),same_ref=set(x['ref'] for x in selected[0])==set(x['ref'] for x in selected[1]))
        if out['delta_ms']>max(spans):obs.append('slower than range')
        for col in ('noise_pct','bias_pct','worst_pct'):
            seq=[[abs(float(x[col])) for x in g] for g in selected]
            delta=max(seq[1])-max(seq[0])
            limit=max(map(spread,seq)) if min(map(len,seq))>1 else None
            out['delta_'+col]=delta;out['within_seed_range_'+col]=limit
            if delta>0 and limit is None:obs.append(col+' higher, single seed')
            elif limit is not None and delta>limit:obs.append(col+' higher than range')
        out['review']=' / '.join(obs) or 'within observed ranges or better'
    write('previous.csv',result);write('repeats.csv',frames);write('budget.csv',budget)
    print('Certified R15 pairs',len(budget),[(x['scene'],x['review']) for x in result if 'delta_ms' in x])
if __name__=='__main__':main()
