"""The test library had not started when the separate bridge suite lost exclusivity."""
import sys,subprocess as sp,re
from pathlib import Path
sys.path.insert(0,'.integrate/rr15')
import delivery13 as a,lane13 as l,proof13 as p
r=Path(__file__).resolve().parent
a.checked_now()
a.verify()
assert r==a.MARK/'library' and l.api.LOCK.read_text().strip()==l.owner
q=r.parent/'qa-crop'
assert 'neoblender_render-' not in (q/'workspace.log').read_text()
assert (q/'queue.log').read_text().splitlines()[-1].endswith('RETURN qa-crop 75')
manifest=q/'qa.sha256'
lines=[row.split('  ',1) for row in manifest.read_text().splitlines()]
(sha,binary),=[item for item in lines if Path(item[1]).name.startswith('neoblender_render-')]
assert l.digest(binary)==sha and Path(binary).parent.resolve()==Path('.integrate/rr15/motion-r1/target/release/deps').resolve()
sp.run(['shasum','-a256','--quiet','-c',manifest],check=True)
l.budget=160
l.eligible=l.eligibility()
if not l.eligible:raise SystemExit(75)
lease=dict(scene='library',head=l.head,owner=l.owner,exclusive=True,limit=l.budget)
l.write(lease,r/'lease-library.json')
dest=r/'unit-tests'
l.launch(dest,[binary,'--test-threads=1'],dict(RAYON_NUM_THREADS='4'))
req,log=p.verify_job(dest,lease)
assert req['program']==sha
assert '0 filtered out' in log
start=(r.parent/'workspace.log').read_text().split('Running unittests src/lib.rs (.integrate/rr15/build/release/deps/neoblender_render-',1)[1].split('test result:',1)[0]
def results(msg):return dict(re.findall(r'^test (\S+) \.\.\. (ok|FAILED|ignored)',msg,re.M))
base,end=results(start),results(log)
assert len(base)==448 and base.keys()==end.keys()
assert all(end[k]=='ignored' if status=='ignored' else end[k]=='ok' for k,status in base.items())
assert base['tests::gpu_matches_cpu_in_a_window']=='FAILED'
l.write(dict(**lease,unfiltered=len(end),passed=sum(v=='ok' for v in end.values()),ignored=sum(v=='ignored' for v in end.values()),changes=[k for k in end if end[k]!=base[k]],patch=l.digest(r.parent/'window/intrinsic-energy.patch'),program=sha),r/'result.json')
print((r/'result.json').read_text())
