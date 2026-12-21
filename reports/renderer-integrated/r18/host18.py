"""Exercise isolated Python packages, video unit tests and both headless bridge tests."""
from common18 import *
import subprocess as sp,re
label,_,name=sys.argv[1:]
out=start(label)
tree=w/'src'
bind(name,'gpu_bench')
assert (w/'current').read_text().strip()==stages[name]
assert (tree/'target/release/libnbmesh.dylib').resolve()==bind(name,'libnbmesh.dylib').resolve()
video=['reports/video-10x/round'+x for x in ('3','10','12','13')]
for f in sp.check_output(['git','ls-tree','-r','--name-only',stages[name],'--',*video]).decode().splitlines():
    if f.endswith('.py'):
        payload=sp.check_output(['git','show',stages[name]+':'+f])
        k=tree/f
        if not k.exists():
            k.parent.mkdir(parents=True,exist_ok=True)
            k.write_bytes(payload)
        assert k.read_bytes()==payload
dirs=sorted({p.parent.relative_to(tree).as_posix() for p in (tree/'bench').rglob('test_*.py')})
rows=[]
for key in dirs+video:
    assert l.timeleft()>60
    f=out/(key.replace('/','-')+'.log')
    cmd=[sys.executable,'-B','-m','unittest','discover','-s',key,'-p','test_*.py','-v']
    q=sp.run(cmd,cwd=tree,stdout=sp.PIPE,stderr=sp.STDOUT,timeout=40)
    f.write_bytes(q.stdout)
    t=q.stdout.decode(errors='replace')
    rows.append(dict(package=key,count=sum(map(int,re.findall(r'(?m)^Ran (\d+) test',t))),skipped=sum(map(int,re.findall('skipped=(\\d+)',t))),rc=q.returncode,
              sha256=l.digest(f),failures=re.findall('(?m)^(?:FAIL|ERROR): .+$',t)))
    l.write(rows,out/'suites.json')
    print(key,rows[-1]['count'],q.returncode,flush=True)
for job in sorted((tree/'neoblender_bridge').glob('test_*.py')):
    l.launch(out/job.stem,[l.blender,'-b','--factory-startup','-Y','--python-exit-code','1','-P',job],{})
assert len(dirs)>=10 and all(row['rc']==0 and row['count'] for row in rows)
print(sum(row['count'] for row in rows),'tests;',sum(row['skipped'] for row in rows),'skipped')
