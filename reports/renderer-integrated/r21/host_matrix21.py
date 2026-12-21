"""Run only deterministic Python gate and control tests against each exact isolated export tree."""
import os,sys,csv,json,hashlib,tempfile,subprocess,shutil,unittest,io
from pathlib import Path
r=Path(__file__).resolve().parent
w=Path('.integrate/rr21').resolve()
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
if len(sys.argv)>1:
    def deny(event,args):
        if event in {'subprocess.Popen','os.system','os.exec','os.posix_spawn','socket.connect'}:
            raise RuntimeError('No renderer launches, subprocess or network in offline checks')
        if event=='open' and isinstance(args[0],str) and (args[0].endswith('.blend') or '/.scene-library/' in args[0]):
            # The control test writes a five-byte stand-in under the private bridge.
            path=Path(args[0]).resolve()
            if not (path.name=='perfume_glass.blend' and path.is_relative_to(w/'bridges'/sys.argv[1]/'.integrate')):
                raise RuntimeError('No scene assets in offline checks')
    sys.addaudithook(deny)
    d=w/'bridges'/sys.argv[1]/'bench'
    suites=['integrated','huge']
    sys.path[:0]=[str(d/f) for f in suites]+[str(d)]
    names=['integrated/test_'+a for a in ['detail_gate','window_gate','release_policy','paired_instance','guide_validation','equal_noise','product_controls','scene_profile']]
    names+=['huge/test_light_range','integrated/test_volume_camera']
    cases={}
    for name in names:
        p=(d/name).with_suffix('.py')
        if not p.exists():continue
        m=__import__(p.stem)
        assert Path(m.__file__).resolve()==p
        run=unittest.defaultTestLoader.loadTestsFromModule(m)
        buf=io.StringIO()
        result=unittest.TextTestRunner(stream=buf,verbosity=0).run(run)
        cases[name]=dict(tests=result.testsRun,skips=len(result.skipped),ok=result.wasSuccessful(),sha=digest(p))
        if not result.wasSuccessful():print(buf.getvalue()[:1900],file=sys.stderr)
    assert cases and sum(q['tests'] for q in cases.values())>0
    print('RESULT '+json.dumps(cases))
    raise SystemExit(0 if all(x['ok'] for x in cases.values()) else 1)
assert __debug__ and shutil.disk_usage(w).free>8*2**30
assert subprocess.check_output(['git','branch','--show-current']).strip()==b'explore/renderer-integrated'
sources=dict(x.split() for x in (r/'real-bridges.txt').read_text().splitlines())
assert sources=={a['name']:a['tree'] for a in csv.DictReader((r/'stages.csv').open()) if a['name']!='aux'}
rows=[];bad={}
for name,tree in sources.items():
    assert json.loads((r/'builds'/(name+'.json')).read_text())['tree']==tree
    with tempfile.TemporaryDirectory(dir=w/'tmp') as tmp:
        env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',TMPDIR=tmp,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
        proc=subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),name],capture_output=True,text=True,env=env,timeout=65)
        if proc.returncode:bad[name]=proc.stderr[-1900:]
        for line in proc.stdout.splitlines():
            if not line.startswith('RESULT '):continue
            for module,res in json.loads(line[7:]).items():rows.append(dict(stage=name,tree=tree,module=module,**res))
with (r/'host-matrix.csv').open('w') as f:
    if rows:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        wr.writeheader();wr.writerows(rows)
print(len(rows),'modules',len(sources),'trees',sum(q['tests'] for q in rows),'cases',sum(q['skips'] for q in rows),'skips',len(bad),'failing')
if bad:
    print(list(bad),next(iter(bad.values()))[-630:])
    raise SystemExit(1)
