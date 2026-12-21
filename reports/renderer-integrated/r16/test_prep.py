"""Prepare the ordinary test root in the isolated coverage worktree."""
from pathlib import Path
import sys,subprocess as sp,os
r=Path(__file__).resolve().parent
v=Path('.integrate/rr15').resolve()
w=v.with_name('rr16')
src=w/'src'
root=Path.cwd()
assert root.name=='nb-integrated-r4'
tree=(w/'current').read_text().strip()
assert tree==(r/'stages.csv').read_text().splitlines()[-1].split(',')[-1]
for path in ['interop/three/node_modules','target/release/hbprobe','target/release/libnbmesh.dylib','.integrate/bpy-python','.integrate/pydeps']:
    target=src/path
    if not (root/path).exists():continue
    target.parent.mkdir(parents=True,exist_ok=True)
    if not target.exists():target.symlink_to(root/path)
    assert target.resolve()==(root/path).resolve()
for rd in [3,10,12,13]:
    path='reports/video-10x/round'+str(rd)
    sp.run(['git','diff','--quiet',tree,'HEAD','--',path],check=True)
    if (root/path).exists():
        target=src/path
        target.parent.mkdir(exist_ok=True,parents=True)
        if not target.exists():target.symlink_to(root/path)
s=(v/'qa14.py').read_text()
s=s.replace("from studio_idle import Monitor","from studio_guard16 import Monitor")
s=s.replace("o=REPORT/'integrated/r15'", """o=REPORT/'integrated/r16/qa'
w=ROOT/'.integrate/rr16'
ROOT=w/'src'
os.environ.update(CARGO_TARGET_DIR=str(w/'cargo'),CARGO_PROFILE_RELEASE_LTO='false',CARGO_PROFILE_RELEASE_CODEGEN_UNITS='8')
assert (o/'ready').exists()
""").replace('mode=sys.argv[1] if len(sys.argv)>1 else \'full\'',"mode='full'")
s=s.replace('job=sp.Popen(cmd,','job=sp.Popen(cmd,cwd=ROOT,').replace('volr15','volr16').replace('ci-check-r15','ci-check-r16')
s=s.replace('if (o/\'post-r10/receipt.json\').exists():\n    test(\'post-r10/metal\',[py,\'.integrate/rr15/gate14.py\',\'metal\'],55)\n','')
s=s.replace("'.integrate/rr15/pytest14.sh'","str(o.parent/'python16.sh')").replace("'.integrate/rr15/local-ci14.sh'","str(o.parent/'cli16.sh')")
s=s.replace("vol.mkdir(exist_ok=True)","vol.mkdir(exist_ok=True,parents=True)")
(r/'checks.py').write_text(s)
s=(v/'pytest14.sh').read_text().replace('$PWD/target/r15bench/','$PWD/../bin/coverage/').replace('../.nb-venv/bin/python3','../../../../.nb-venv/bin/python3')
s=s.replace('set -e','set -u\nrc=0').replace('discover -s "$suite"','discover -s "$suite" || rc=1').replace('sampling_test.py','sampling_test.py || rc=1')
s+='''for suite in bench/integrated/compat bench/huge bench/volume/v9;do
 echo "$suite"
 ../../../../.nb-venv/bin/python3 -m unittest discover -s "$suite" || rc=1
done
exit "$rc"
'''
(r/'python16.sh').write_text(s)
s=(v/'local-ci14.sh').read_text().replace('ci-check-r15','ci-check-r16').replace('target/r15bench/','../bin/coverage/')
(r/'cli16.sh').write_text(s)
