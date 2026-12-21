"""Separate per-command coverage, hot trace and end-only OIDN calls. No synthesized elapsed times."""
from pathlib import Path
import csv,json,re,statistics as st
r=Path(__file__).resolve().parent
d=r/'evidence/junkIndependent'
def load(f):return json.loads((d/f).read_bytes())
def table(name,rows):
 with (r/name).open('w') as handle:
    c=csv.DictWriter(handle,fieldnames=list(rows[0]),lineterminator='\n')
    c.writeheader()
    c.writerows(rows)
assert load('manifest.json')['rc']==0
owner=load('manifest.json')['owner']
records=[]; detail=[]
for i,mode in enumerate(('feedback','capped','capped','feedback'),1):
    result=load(f'post{i}/result.json')['result']
    q=load(f'quality-{i}.json')
    req=load(f'post{i}/request.json')
    assert q['owner']==req['owner']==owner and q['mode']==mode and q['filter_only']
    t=result['trace']
    assert not t['noisy_guides'] and t['sample_group']==4 and t['spp']==12
    assert req['flags']['NB_BOUNDED_STATIC']==int(mode=='capped')
    assert req['flags']['NB_COMPARE_FILTERS']==req['flags']['NB_PROGRESS_BANDS']==1
    assert q['standard_ok'] and q['quality'] and q['standard_raw']==result['rows'][1]['sha']
    path=d/f'post{i}/run.log'
    if path.exists():
        s=path.read_text()
        begin=re.findall(r'R20_BEGIN (\d+ \d+ \d+ \d+ \d+ \d+)',s)
        end=re.findall(r'R20_END (\d+ \d+ \d+ \d+ \d+ \d+) ([0-9.]+)',s)
        assert begin==[x for x,y in end] and len(end)==len(t['submission_ms'])
        assert 'R20_SAFETY_BACKOFF' not in s
        for j,(k,ms) in enumerate(end):
            frame,group,phase,start,n,pid=map(int,k.split())
            assert phase==0 and n*t['width']*4<=3<<18 and abs(float(ms)-t['submission_ms'][j])<1e-5
            detail.append(dict(order=i,frame=frame,group=group,start=start,rows=n,pid=pid,ms=ms))
    else:
        for row in csv.DictReader((r/'junk-commands.csv').open()):
            if int(row['order'])==i:detail.append({k:(v if k=='ms' else int(v)) for k,v in row.items()})
    part=[z for z in detail if z['order']==i]
    assert len(part)==len(t['submission_ms'])
    assert all(abs(v-float(z['ms']))<1e-5 for z,v in zip(part,t['submission_ms']))
    for frame in range(3):
        for group in range(3):
            pos=0
            for z in part:
                if z['frame']==frame and z['group']==group:
                    assert z['start']==pos
                    pos+=z['rows']
            assert pos==t['height']
    hot=[z for z in part if z['frame']>0]
    records.append(dict(owner=owner,order=i,mode=mode,rows=len(part),hot_count=len(hot)/2,peak=max(t['submission_ms']),
        gpu=sum(float(z['ms']) for z in hot)/2,trace=st.mean(t['trace_ms'][1:]),normal_denoise=t['denoise_ms'][1],
        prefilter=q['prefilter_ms'],noisy=q['noisy_ms'],diff=q['prefilter_ms']-q['noisy_ms'],
        standard_noise=q['standard']['noise_pct'],noisy_noise=q['neo']['noise_pct'],cy_noise=q['cycles']['noise_pct'],
        standard_raw=q['standard_raw'],noisy_raw=q['neo_raw']))
table('junk-commands.csv',detail)
table('junk-pairs.csv',records)
for row in records:print(row['mode'],*(round(row[k],3) for k in ('hot_count','trace','gpu','peak','prefilter','noisy','diff','standard_noise','noisy_noise')))
