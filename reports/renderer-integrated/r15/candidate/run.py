"""R15 candidate validation. Deliberate CPU controls and two explicit Metal routes. No timings."""
from pathlib import Path
import sys,subprocess
sys.path.insert(0,'.integrate/rr15')
import delivery13 as a,lane13 as l,proof13 as p
root=Path(__file__).resolve().parent
a.checked_now()
a.verify()
assert root==a.MARK/'candidate'
assert l.api.LOCK.read_text().strip()==l.owner
subprocess.run(['shasum','-a256','-c',root/'manifest.sha256'],check=True)
l.budget=240
l.eligible=l.eligibility()
if not l.eligible:raise SystemExit(75)
lease=dict(scene='candidate',head=l.head,owner=l.owner,exclusive=l.eligible,limit=l.budget)
l.write(lease,root/'lease-candidate.json')
w=Path('.integrate/rr15').resolve()
for route in ('cpu','wave','fused'):
    for label in ('before','after'):
        l.require_budget(32)
        target=root/(label+'-'+route)
        assert not target.exists()
        device='cpu' if route=='cpu' else 'metal'
        flags=dict(NB_WAVEFRONT=int(route=='wave'),NB_BENCH_LINEAR=1,NB_ADAPTIVE='off',NB_CORE_TRACE=0,NB_RENDER_CORE=0,
                   NB_CORE_DIFFUSE=0,BENCH_REQUIRE_GPU=int(device=='metal'),DENOISE=0,RAYON_NUM_THREADS=3)
        binary=w/'test-tools'/('sheet-'+label)
        l.launch(target,[binary,w/'sheets',target,route],flags)
        request,msg=p.verify_job(target,lease)
        assert msg.count('SHEET '+device+' ')==12
        if device=='metal':
            observed=[line for line in msg.splitlines() if 'R15_SHEET wave=' in line]
            expected='true' if route=='wave' else 'false'
            assert len(observed)==12 and all(line.endswith(expected) for line in observed),observed
        files=sorted(target.glob('*.f32'))
        assert len(files)==12 and all(f.stat().st_size==24*24*3*4 for f in files)
        l.write(dict(**lease,route=route,device=device,program=l.digest(binary),files={f.name:l.digest(f) for f in files}),target/'receipt.json')
        print(label,route,'12 frames verified',flush=True)
