"""No Metal, Blender, OIDN, application launches or GPU harnesses. Only the audited host suites."""
from pathlib import Path
import subprocess as sp,sys,os,re,csv,json,hashlib
w=Path('.integrate/rr21').resolve()
r=Path(__file__).resolve().parent
stage=sys.argv[1]
assert stage in ('candidate','hard7d92a8')
assert (w/'current').read_text().strip()==json.loads((r/'builds'/(stage+'.json')).read_text())['tree']
built=(r/('tests-build-'+stage+'.log')).read_text()
assert 'Finished ' in built
rows=[]
for name in ('neoblender_dsl','neoblender_ir','neoblender_render'):
    f,=[Path(a) for a in re.findall(r'Executable unittests src/lib.rs \((.+?)\)',built) if Path(a).name.startswith(name+'-')]
    assert f.is_relative_to(w/'cargo/release/deps')
    def run(*args):return sp.check_output([str(f),*args],cwd=w/'src/crates'/name.replace('_','-'),env=dict(os.environ,RAYON_NUM_THREADS='3',NEOBLENDER_DAEMON='0',NB_DEVICE='cpu',TMPDIR=str(w/'tmp')),text=True)
    listed=[t[:-6] for t in run('--list').splitlines() if t.endswith(': test')]
    allowed=listed
    if name=='neoblender_render':
        allowed=[t for t in listed if t.startswith(('huge::instanced::','adaptive::tests::','sampler::tests::','metal_pt::beam::tests::')) or t in (
            'metal_pt::inline_opaque_cache_disjoint','metal_pt::small_area_light_specializations_keep_distinct_cache_slots')]
        assert len(allowed)>=66
        assert not any('gpu_matches' in t or 'volume_camera_uses' in t for t in allowed)
        if stage=='hard7d92a8':assert len([t for t in allowed if '::beam::' in t])==4
    t=run('--test-threads=1','--exact',*allowed)
    path=r/f'tests-host-{stage}-{name}.log'
    path.write_text(t)
    assert len(allowed)==len(re.findall(r'(?m)^test .* \.\.\. ok$',t))
    rows.append(dict(module=name,total=len(listed),passed=len(allowed),not_run=len(listed)-len(allowed),binary_sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
print(rows)
(r/('tests-host-'+stage+'.json')).write_text(json.dumps(rows,indent=2)+'\n')
