"""Recompute R1 go/no-go decisions from complete paired measurements only."""
from pathlib import Path
import math,statistics as st,json,csv,itertools
r=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def chk(expr,cause):
    if not expr:raise ValueError(cause)
def linear(z):
    chk(len(z['rgb_pct'])==3 and z['noise_pct']>=0 and math.isfinite(z['noise_pct']),'noise')
    chk(math.isclose(max(map(abs,z['rgb_pct'])),z['worst_pct']) and math.isfinite(z['bias_pct']),'bias')
    return z['worst_pct']<=3 and abs(z['bias_pct'])<=2
def group(rows):
    leases={d['owner']:d['label'] for d in csv.DictReader((r/'leases.csv').open()) if d['exit']=='0' and int(d['lease_s'])<=570}
    out=[]
    primary=['baseline','before','off','on','r1off','r1on','joff','jon']
    for key,bunch in itertools.groupby(sorted(rows,key=lambda t:t['label']),key=lambda t:t['label']):
        split=key in ('splitPhone','splitClass','splitMonster')
        ss=['baseline','before','off','r1off','r1on','fcoff','fcon'] if split else primary
        stages=['tests','directional','emit','speedR1','speedR1','speedFc','speedFc'] if split else ['tests','directional','emit','emit','speedR1','speedR1','auxR1','auxR1']
        if key in ('factorPhone','factorClass','factorMonster'):
            ss=stages=['clock','hostOnly','shaderOnly','directional']
        data=list(bunch)
        first=data[0]
        scene=first['scene']
        proj=scene in ('classroom','monster')
        spk=scene=='speaker_light'
        glass=scene=='perfume_glass'
        tags=(['fine','focus'] if spk else ['bounded'] if glass else ss)
        if key=='r1classEnd':
            chk(scene=='classroom','new candidate comparison')
            tags=ss[4:]
        expected=[17431]*2 if proj else ([365,2027,7919,10001,10002,10003] if spk else [365,2027,7919])
        chk(sorted(set(z['tag'] for z in data))==sorted(tags),'arms')
        for z in data:
            chk(all(z[k]==first[k] for k in ('scene','owner','ref','source','cy_ms','cy_times','cy','cy_raw','profile','cel')),'inconsistent cohort')
            chk(leases.get(z['owner'])==key and z['metal'] and z['profile']=='scene','lease')
            b=read(r/'builds'/(z['stage']+'.json'))
            chk(b['tree']==z['tree'] and b['sha256']['production' if proj else 'gpu_bench']==z['program'],'source')
            for k in ('source','raw','ref','cy_raw','program'):chk(len(z[k])==64 and all(a in '0123456789abcdef' for a in z[k]),k)
            for k,f in [('times','ms'),('cy_times','cy_ms')]:
                t=z[k]
                chk(len(t)==3 and min(t)>0 and all(map(math.isfinite,t)) and z[f]==st.median(t[int(proj):]),'clock')
            chk(z['cy_spp']==(32 if spk or proj else 512 if glass else 256),'Cycles tier')
            chk(z['cap']==(192 if spk else 12 if proj else 320 if glass else 144),'Neo cap')
            chk(0<z['actual']<=z['cap'] and 'NB_STILL_SPECIALIZE' not in z['flags'],'samples')
            chk(int(z['flags'].get('NB_RENDER_CORE',1))==int(z['flags'].get('NB_CORE_TRACE',1))==0,'core')
            if spk:
                mn={'fine':32,'focus':16}[z['tag']]
                f=z['flags']
                chk(z['stage']=='speedR1' and z['cel']=={} and z['emit'] and z['first']==mn+16,'speaker route')
                chk((f['NB_WAVEFRONT'],f['NB_ADAPTIVE'],f['NB_ADAPTIVE_MIN'],f['NB_STILL_EMITTER_COVERAGE'])==(1,.12,mn,1),'settings')
                chk(f['NB_CORE_PACED']==1 and f['NB_CORE_TRACE_PATHS']==131072 and z['safe_tiles'],'bounded paths')
            elif glass:
                f=z['flags']
                chk(key=='perfumeSafe' and z['stage']=='auxR1' and not z['emit'],'separate perfume route')
                chk(z['guides'] and f['NB_GUIDE_BOUNDED']==1 and f['NB_GUIDE_COMPACT']==4,'bounded guides')
                chk((f['NB_WAVEFRONT'],f['NB_ADAPTIVE'],f['NB_ADAPTIVE_MIN'])==(1,.003,1),'perfume sampling')
            else:
                chk(z['stage']==dict(zip(ss,stages))[z['tag']],'comparison')
                chk(not z['emit'] and bool(z['flags'].get('NB_STILL_EMITTER_COVERAGE',0))==(z['tag'] in ('on','r1on','jon','fcon')),'inactive branch')
        for arm in tags:
            trial=[x for x in data if x['tag']==arm]
            chk([x['seed'] for x in trial]==expected,'missing seed or order')
            passed=sum(linear(t['cy']) and linear(t['score']) and t['score']['noise_pct']<=t['cy']['noise_pct'] for t in trial)
            def med(k):return st.median(t[k] for t in trial)
            def worst(k):return max(abs(t['score'][k]) for t in trial)
            span=st.median(max(t['times'][int(proj):])-min(t['times'][int(proj):]) for t in trial)
            out.append(dict(label=key,owner=first['owner'],scene=scene,arm=arm,n=len(trial),passes=passed,
                ms=med('ms'),cycles=first['cy_ms'],avg_spp=med('actual'),trace=med('trace'),denoise=med('denoise'),hot_span=span,
                order_span=(max(x['ms'] for x in trial)-min(x['ms'] for x in trial)),
                noise=worst('noise_pct'),c_noise=first['cy']['noise_pct'],bias=worst('bias_pct'),worst=worst('worst_pct'),
                ratio=first['cy_ms']/med('ms') if passed==len(trial) and not glass and not key.startswith('factor') else None))
    return out
if __name__=='__main__':
    data=group(read(r/'r1pairs.json'))
    chk(data==read(r/'r1totals.json'),'summary mismatch')
    print(len(data),'arms verified')
