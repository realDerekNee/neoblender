"""Sensitivity to independent reference halves and directly measured stage medians."""
from pathlib import Path
from statistics import median
import csv,json,numpy as np
import lane13 as l
import equal_noise as e

for label in ['spring','junk','junkplain']:
    d=l.o/'huge'/label
    if not (d/'quality.json').exists():continue
    if not any(' END '+label+' ' in r for r in (l.o/'queue.log').read_text().splitlines()):continue
    records={k:l.read(d/k/'result.json') for k in ['cycles','ref','capture','trace','post']}
    w,h=records['cycles']['result']['transport']['res']
    shape=(h,w,3)
    raw=lambda p:e.load(d/p,shape)
    cy=raw('cycles/32-17431.rgb')
    n=raw('post/2.rgb')
    a,b=raw('ref/128-233.rgb'),raw('ref/128-9941.rgb')
    common=(a+b)/2
    rows=[]
    for part,ref in [('A',a),('B',b),('AB',common)]:
        for who,img in [('Cycles',cy),('Neo',n)]:
            r=e.score(img,ref)
            rows.append(dict(reference=part,method=who,**r))
        print(label,part,*[round(r['noise_pct'],4) for r in rows[-2:]],e.passes(rows[-1],rows[-2]))
    with (d/'sensitivity.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
    native=records['trace']['result']
    post=records['post']['result']
    result=dict(trace_ms=median(native['trace_ms'][1:]),native_ms=median(native['ms'][1:]),
                handoff_ms=median(native['handoff_ms'][1:]),post_ms=median(r['ms'] for r in post['rows'][1:]),
                peak_gib={k:[bytes/2**30 for bytes in z['peak']] for k,z in records.items()},
                scratch_bytes=l.read(d/'end.json')['bytes'],camera_warning_counts={k:(d/k/'run.log').read_text().count('WARNING Invalid driver') for k in records})
    l.write(result,d/'resources.json')
    print(label,[(k,round(v,2)) for k,v in result.items() if k.endswith('_ms')])
