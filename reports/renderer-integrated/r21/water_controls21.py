"""Confirm inherited adaptive budget, camera-source selection and the isolated gate. No rendering."""
import os,sys,csv,hashlib,tempfile,re,json,subprocess as sp
from pathlib import Path
r=Path(__file__).resolve().parent
w=Path('.integrate/rr21').resolve()
s='hard7d92a8'
proof=json.loads((r/f'tests-host-{s}.json').read_text())[-1]
assert proof['module']=='neoblender_render'
f,=[Path(a) for a in re.findall(r'Executable unittests src/lib.rs \((.+?)\)',(r/f'tests-build-{s}.log').read_text()) if Path(a).name.startswith('neoblender_render-')]
assert hashlib.sha256(f.read_bytes()).hexdigest()==proof['binary_sha256']
jobs=['metal_still::specular_budget_respects_original_checks_and_never_extends_the_cap','metal_pt::generic_runtime_and_offline_metal_receive_the_same_source']
run=sp.check_output([str(f),'--test-threads=1','--exact',*jobs],text=True,env=dict(os.environ,NB_DEVICE='cpu'))
assert '2 passed; 0 failed;' in run
(r/'water-tests.log').write_text(run)
def git(*args):return sp.check_output(['git',*args]).decode()
st={q['name']:q['tree'] for q in csv.DictReader((r/'stages.csv').open())}
orig,=[q for q in csv.DictReader((r.parent/'r20/chain.csv').open()) if q['commit'].startswith('16a645e9')]
assert orig['stage']=='sp16a645'
source=git('show','e1604112:reports/lagging-speed/r3/WATER.md')
terms=dict(NB_STILL_LOBE_LIMIT=1,NB_STILL_RESERVE_FROM=256,NB_STILL_RESERVE='through',NB_STILL_THIN=1)
for name,v in terms.items():assert name+'='+str(v) in source
assert '4096' in source
for key in ['prior','candidate',s]:
    a=git('show',st[key]+':crates/neoblender-render/src/metal_pt.rs')
    b=git('show',st[key]+':crates/neoblender-render/src/metal_still.rs')
    assert all('"'+k[3:]+'"' in a for k in terms)
    assert '!(64..cap).contains(&first)' in b and '"through" => 2' in b
    assert 'specular reserve from={} mask={} cap={spp}' in a
    assert '4 * first < cap' in b and 'adaptive.is_check(4 * first)' in b
assert '640,360,256,seed' in (r.parent/'r20/water_short20.py').read_text()
z=dict(origin=orig,proposal='C',source='e1604112:reports/lagging-speed/r3/WATER.md',tree=st[s],stage=s,checked=['prior','candidate',s],gpu_ran=False,
       frame=[640,360],neo_cap=4096,cycles=8192,baseline_cap=256,adaptive=0.005,env={**terms,'NB_GUIDE_BOUNDED':1,'NB_GUIDE_COMPACT':4,'NB_STILL_EXACT_GUIDES':0,'HB_STILL_EXACT_GUIDES':0},
       expected_debug='specular reserve from=256 mask=2 cap=4096',additional_check_at=1024)
(r/'water-controls.json').write_text(json.dumps(z,indent=2)+'\n')
print(run.strip())
