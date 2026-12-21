"""Isolate CPU/Metal differences on the workspace test fixture only. No timings."""
from pathlib import Path
import sys,subprocess
sys.path.insert(0,'.integrate/rr15')
import delivery13 as a,lane13 as l,proof13 as p
root=Path(__file__).resolve().parent
a.checked_now()
a.verify()
assert root==a.MARK/'window'
assert l.api.LOCK.read_text().strip()==l.owner
subprocess.run(['shasum','-a256','-c',root/'manifest.sha256'],check=True)
l.budget=160
l.eligible=l.eligibility()
if not l.eligible:raise SystemExit(75)
lease=dict(scene='window',head=l.head,owner=l.owner,exclusive=l.eligible,limit=l.budget)
l.write(lease,root/'lease-window.json')
dest=root/'pairs'
assert not dest.exists()
binary=Path('.integrate/rr15/test-tools/test_window').resolve()
l.launch(dest,[binary,dest],dict(NB_BENCH_LINEAR=1,RAYON_NUM_THREADS=3))
req,msg=p.verify_job(dest,lease)
files=[x for x in dest.iterdir() if x.suffix in {'.f32','.rgba'}]
assert len(files)==92 and msg.count('WINDOW ')==46
assert all(f.stat().st_size==61*45*(12 if f.suffix=='.f32' else 4) for f in files)
l.write(dict(**lease,program=l.digest(binary),files={f.name:l.digest(f) for f in sorted(files)}),dest/'receipt.json')
print('23 matched variants, 46 images and 46 linear buffers')
