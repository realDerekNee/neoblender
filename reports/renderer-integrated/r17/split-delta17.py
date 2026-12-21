"""Inactive switch diagnostics, always compare the same seed and the same control receipt."""
from r1verify import *
def effects(rows):
    group(rows)
    result=[]
    for label in ('splitPhone','splitClass','splitMonster'):
        data=[z for z in rows if z['label']==label]
        if not data:continue
        def trial(tag):
            seq=[x for x in data if x['tag']==tag]
            chk(seq and all(not v['emit'] for v in seq),'active')
            return seq
        for before,after in [('baseline','before'),('before','off'),('off','r1off'),('r1off','r1on'),('r1off','fcoff'),('r1on','fcon'),('fcoff','fcon'),('baseline','fcoff')]:
            a,b=trial(before),trial(after)
            mobile=a[0]['scene']=='phone_dark'
            delta=[];span=[]
            for x,y in zip(a,b,strict=True):
                chk(all(x[k]==y[k] for k in ('owner','scene','ref','cy_raw','seed','source','cap','cy_spp')),'not paired')
                if before[:2]==after[:2]:chk(x['program']==y['program'],'switch program changed')
                delta.append(y['ms']-x['ms'])
                for t in [x,y]:
                    warm=t['times'][int(not mobile):]
                    span.append(max(warm)-min(warm))
            order=max(max(v['ms'] for v in seq)-min(v['ms'] for v in seq) for seq in (a,b)) if not mobile else 0
            def mid(seq,k):return st.median(v[k] for v in seq)
            def diff(k):return mid(b,k)-mid(a,k)
            cost=diff('ms')
            def score_delta(k):
                return max(abs(y['score'][k])-abs(x['score'][k]) for x,y in zip(a,b))
            result.append(dict(scene=a[0]['scene'],owner=a[0]['owner'],before=before,after=after,
                a=mid(a,'ms'),b=mid(b,'ms'),delta_ms=cost,pct=100*cost/mid(a,'ms'),
                trace_delta=diff('trace'),denoise_delta=diff('denoise'),
                median_matched_delta=st.median(delta),delta_low=min(delta),delta_high=max(delta),
                hot_span=max(span),order_span=order,slower=cost>max(*span,order),
                noise_change=score_delta('noise_pct'),bias_change=score_delta('bias_pct'),
                worst_change=score_delta('worst_pct'),identical=sum(x['raw']==y['raw'] for x,y in zip(a,b)),n=len(a),
                eligible=all(linear(x['score']) and linear(x['cy']) and x['score']['noise_pct']<=x['cy']['noise_pct'] for x in a+b)))
    return result
if __name__=='__main__':
    info=effects(read(r/'r1pairs.json'))
    if info:
        with (r/'split-deltas.csv').open('w') as f:
            out=csv.DictWriter(f,fieldnames=list(info[0]),lineterminator='\n')
            out.writeheader()
            out.writerows(info)
        for z in info:
            if z['after'] in ('fcoff','fcon'):
                print(z['scene'],z['before'],z['after'],*[round(z[k],2) for k in ('delta_ms','pct','trace_delta','denoise_delta','hot_span','order_span')],z['slower'],z['identical'],z['n'])
