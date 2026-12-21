"""Supplemental host-only tests for the new import. The earlier full-suite failure stands."""
from pathlib import Path
import csv,json,hashlib,os,sys,subprocess as sp,shutil,re
r=Path(__file__).resolve().parent
w=Path('.integrate/rr18').resolve()
src=w/'src'
assert __debug__ and shutil.disk_usage(w).free>8*2**30
stamp=json.loads((r/'builds/up362.json').read_text())['tree']
assert stamp==(w/'current').read_text().strip()
remote=sp.check_output(['git','rev-parse','362d9d26']).decode().strip()
results={}
env=dict(os.environ,CARGO_TARGET_DIR=str(w/'cargo'),CARGO_PROFILE_RELEASE_LTO='false',
         CARGO_PROFILE_RELEASE_CODEGEN_UNITS='8',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',
         RAYON_NUM_THREADS='4',NEOBLENDER_DAEMON='0',PYTHONDONTWRITEBYTECODE='1')
for row in csv.DictReader((r/'upstream.csv').open()):
    target=row['file']
    assert sp.check_output(['git','show',remote+':'+target])==(src/target).read_bytes()
def test(label,cmd):
    f=r/('upstream-'+label+'.log')
    with f.open('wb') as fp:
        rc=sp.run(cmd,env=env,cwd=src,stdout=fp,stderr=sp.STDOUT,timeout=210).returncode
    text=f.read_text()
    results[label]=dict(returncode=rc,cmd=cmd,tree=stamp,sha=hashlib.sha256(f.read_bytes()).hexdigest())
    if label=='rust':
        results[label]['n']=text.count(' ... ok')
        assert 'lamp_specialization_requires_uniform_kind_and_complete_visibility ... ok' in text
        assert 'wave_commands_bound_all_sample_lanes_even_on_the_last_band ... ok' in text
    else:
        results[label]['n']=int(re.search(r'Ran (\d+) tests',text)[1])
        assert 'test_nested_bump_translates_height_samples' in text and 'test_distance_and_both_mix_orders' in text
    print(label,results[label]['n'],rc)
    assert rc==0
test('rust',['cargo','test','-p','neoblender-render','--release','--locked','--offline','-j3','--features','huge-scenes,bench-linear','--lib','huge::instanced::tests::'])
test('bridge',[sys.executable,'-B','-m','unittest','discover','-s','bench/huge','-v'])
(r/'upstream-qa.json').write_text(json.dumps(results,indent=2)+'\n')
