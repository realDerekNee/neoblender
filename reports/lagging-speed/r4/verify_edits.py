"""Validate the isolated Neo-only edit tables from the exported records."""
from collections import defaultdict,Counter
from pathlib import Path
from statistics import median,geometric_mean
from math import isclose
from verify import rows,close
import json
def main():
    leases={r['ticket']:r for r in rows('leases')}
    events=defaultdict(list)
    for x in rows('editing-frames'): events[x['ticket']].append(x)
    reports=rows('editing')
    assert len(reports)==len(events)
    for r in reports:
        ticket=r['ticket'];lease=leases[ticket]
        assert lease['outcome']=='accepted' and lease['scored']=='False' and lease['activity'].startswith('edit_only ')
        assert all(json.loads(lease['other_'+t])==[] for t in ('start','during','end'))
        enabled=r['batch']=='lights'
        count=4 if r['scene']=='h' else 3
        captures=defaultdict(list)
        assert len(set(x['binary_sha'] for x in events[ticket]))==1
        for x in events[ticket]:captures[x['run']].append(x)
        sequence=sorted(captures,key=lambda k:int(k[1:3]))
        assert len(sequence)==2*int(r['count'])
        steps='AB'*(len(sequence)//4)
        assert ''.join(k[0]for k in sequence)==steps+steps[::-1]
        for run in sequence:
            samples=captures[run]
            assert [int(x['i']) for x in samples]==list(range(count))
            if enabled:
                assert [float(x['light'])for x in samples]==[.5,2.,1.]
                assert [int(x['seed'])for x in samples]==[17431]*3
                assert len({x['linear_sha']for x in samples})==3
            else:
                seeds=[int(x['seed'])for x in samples]
                assert all(a-b==41 for a,b in zip(seeds,seeds[1:]))
            if run.startswith('A'):assert all(x['status']=='off' for x in samples)
            elif enabled:assert samples[0]['status']=='miss' and all(x['status'] in ('hit','miss') for x in samples[1:])
            else:assert [x['status']for x in samples]==['miss']+['bypass']*(count-1)
        a,b=[[captures[k] for k in sequence if k.startswith(side)] for side in 'AB']
        for x,y in zip(a,b):
            assert [p['seed']for p in x]==[p['seed']for p in y]
            if enabled:assert [p['linear_sha'] for p in x]==[p['linear_sha'] for p in y]
        assert int(r['same'])==sum(x[-1]['linear_sha']==y[-1]['linear_sha']for x,y in zip(a,b))
        states=Counter(x['status'] for x in events[ticket])
        for k in ('off','miss','bypass','hit'):assert states[k]==int(r[k])
        for col,label in [('ms','warm_ms'),('trace_ms','trace_ms'),('denoise_ms','denoise_ms')]:
            left,right=[[median(float(x[col])for x in sample[1:]) for sample in side]for side in (a,b)]
            close(r[label+'_A'],median(left));close(r[label+'_B'],median(right))
            ratios=[y/x for x,y in zip(left,right)]
            n=len(ratios)//2
            close(r[label+'_median_pct'],100*(median(ratios)-1))
            for name,q in [('forward',ratios[:n]),('reverse',ratios[n:])]:
                close(r[label+'_'+name+'_pct'],100*(geometric_mean(q)-1))
        print(ticket,r['batch'],r['scene'],len(events[ticket]),'frames',dict(states))
if __name__=='__main__':main()
