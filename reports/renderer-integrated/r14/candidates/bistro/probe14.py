"""A single non-timing FIFO compatibility inspection without opening any held-out scene."""
from pathlib import Path
import sys,time,json,os
sys.path.insert(0,str(Path.cwd()/'.integrate/rc14'))
import lane13 as l, delivery13 as a, delivery_large13 as large
a.verify()
assert l.owner==l.api.LOCK.read_text().strip() and l.o==a.MARK
l.budget=185
base=l.o/'candidates/bistro'
l.eligible=l.eligibility()
l.write(dict(owner=l.owner,exclusive=l.eligible,head=l.head,candidate=l.digest('.integrate/bistro14/adapter.patch')),base/'lease.json')
if not l.eligible:raise SystemExit(75)
for test in ['before','after']:
    l.require_budget(10)
    v=l.launch(base/test,[l.blender,'-b','--factory-startup','-Y','-t','2','--python-exit-code','3','-P',base/'scalar14.py','--',test],limit=22)
    print([s for s in v.stdout.splitlines() if s.startswith('Atlas RGB')])
    assert ('EXPECTED_BASELINE_FAILURE' if test=='before' else 'CANDIDATE_PASS') in v.stdout
    assert 'GPU render' not in v.stdout
taken={}
for key in ('monster','classroom','spring','junk'):
    l.require_budget(18)
    src,entry=large.source(l,key)
    q=l.launch(base/key,[l.blender,'-b','--factory-startup','-Y','--disable-depsgraph-on-file-load','-t','3',src,'--python-exit-code','2','-P',base/'inspect14.py'],limit=25)
    row,=[json.loads(s.split(' ',1)[1]) for s in q.stdout.splitlines() if s.startswith('PROBE_FEATURES ')]
    taken[key]=dict(row,source=l.digest(src))
    print(key,row['route'],row['film_exposure'],row['linked'],flush=True)
    l.write(taken,base/'inventory.json')
