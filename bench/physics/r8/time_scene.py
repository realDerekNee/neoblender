"""Alternate full-scene captures and renderers within a single parent FIFO lease."""
from pathlib import Path
import sys
import hashlib
import json
import os
import runpy
import statistics

if int(Path(os.environ['NB_BENCH_LOCK']).read_text()) != os.getppid():
    raise RuntimeError('parent FIFO lease missing')
old, new, old_bin, new_bin, out = map(Path, sys.argv[1:])
os.environ.update(R8_LEASE='1', NB_DEBUG='1', R8_RUNS='3', NB_STILL_GLOBAL_LIGHTS='0')
samples=[]
for j, (key, src, bin_path, case) in enumerate((('r7',old,old_bin,'original'),('r8',new,new_bin,'actual-rr'),
                                                ('r8',new,new_bin,'actual-rr'),('r7',old,old_bin,'original'))):
    p = str(Path(__file__).with_name('compare.py'))
    tag='block'+str(j)
    sys.argv=[p,str(src),str(out),str(bin_path),tag,'64',case]
    runpy.run_path(p,run_name='__main__')
    data,=[json.loads(r[7:]) for r in (out/case/(tag+'.log')).read_text().splitlines() if r.startswith('RESULT ')]
    assert data['device']=='metal' and len(data['trace_ms'])==3
    samples.append(dict(tag=key,sha256=hashlib.sha256(bin_path.read_bytes()).hexdigest(),**data))
report = {}
for mode in ('trace_ms','ms'):
    for cold in (False,True):
        key=('first_' if cold else 'warm_')+mode
        a,b=[statistics.median(v for s in samples if s['tag']==k for i,v in enumerate(s[mode]) if (i==0)==cold)
             for k in ('r7','r8')]
        report[key]=dict(r7=a,r8=b,time_ratio=b/a)
print(report)
(out/'scene-speed.json').write_text(json.dumps(dict(raw=samples,medians=report),indent=2)+'\n')
