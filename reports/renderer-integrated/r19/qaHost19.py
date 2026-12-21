"""Exercise isolated Python packages, video unit tests and both headless bridge tests."""
from common19 import *
import subprocess as sp,re
label,_,name=sys.argv[1:]
out=start(label)
source,tag=stages[name],stages['candidate']
assert sp.check_output(['git','diff','--name-only',tag,source]).decode().splitlines() in [[],['bench/huge/bridge/node_graph.py']]
bind('candidate','gpu_bench')
l.head=source
tree=w/'host-checks'/(name+'-'+label)
tree.mkdir(exist_ok=True,parents=True)
assert shutil.disk_usage(tree).free>8*2**30
def received(path):
    if not (tree/path).exists():
        data=sp.check_output(['git','archive',source,path])
        sp.run(['tar','-x','-C',str(tree)],input=data,check=True)
for f in ('bench','crates','interop','neoblender_bridge','examples','reports/renderer-core','README.md','Cargo.toml','SKILL.md','llms.txt','docs'):
    received(f)
for n in ('vol2','vol4','vol8'):
    dest=tree/'target'/n
    if not dest.exists():
        shutil.copytree(root/'.integrate/rr17/src/target'/n,dest)
sp.run(['sh','bench/huge/build_planes.sh'],cwd=tree,check=True)
l.write(dict(tree=source,files={s:l.digest(tree/s) for s in ('bench/huge/bridge/node_graph.py','target/release/libnbplanes.dylib')}),out/'test-tree.json')
video=['reports/video-10x/round'+x for x in ('3','10','12','13')]
for f in sp.check_output(['git','ls-tree','-r','--name-only',stages[name],'--','reports/video-10x/']).decode().splitlines():
    if f.endswith('.py'):
        payload=sp.check_output(['git','show',stages[name]+':'+f])
        k=tree/f
        if not k.exists():
            k.parent.mkdir(parents=True,exist_ok=True)
            k.write_bytes(payload)
        assert k.read_bytes()==payload
for f,src in [('hb',w/'cargo/release/hb'),('neoblender',bind('candidate','neoblender')),('libnbmesh.dylib',bind('candidate','libnbmesh.dylib')),('hbprobe',root/'target/release/hbprobe')]:
    dest=tree/'target/release'/f
    if not dest.exists():shutil.copy2(src,dest)
    assert l.digest(dest)==l.digest(src)
nested=tree/'bench/eval/hbprobe/target/release/hbprobe'
nested.parent.mkdir(parents=True,exist_ok=True)
if not nested.exists():shutil.copy2(tree/'target/release/hbprobe',nested)
dirs=sorted({p.parent.relative_to(tree).as_posix() for p in (tree/'bench').rglob('test_*.py')})
for x in ('r2','r3','r10','r11','r12','r13'):
    (tree/'.experiment'/x).mkdir(parents=True,exist_ok=True)
rows=[]
for key in dirs+video+['bench/volume/sampling_test.py']:
    assert l.timeleft()>60
    f=out/(key.replace('/','-')+'.log')
    cmd=[sys.executable,'-B','-m','unittest','discover','-s',key,'-p','test_*.py','-v']
    if key.endswith('.py'):
        cmd=[sys.executable,'-B',key,'-v']
    packages=[root/'.integrate/pydeps']
    if key=='bench/volume/v9':
        packages=[tree/f'bench/volume/v{i}' for i in (9,8,7,5,4,3,2)]+[tree/'bench/core']+packages
    if key.startswith('reports/video-'):
        packages+=[tree/'reports/video-10x'/part for part in ('production','round11','round10','round9','round8')]
    flags=dict(os.environ,HB_BIN=str(tree/'target/release/neoblender'),HBPROBE_BIN=str(tree/'target/release/hbprobe'),HB_EVAL_BPY_PYTHON=str(root/'.integrate/bpy-python'),CAUSTICS_OUT=str(r.parent.parent/'caustics'),PYTHONPATH=os.pathsep.join(map(str,packages)))
    q=sp.run(cmd,cwd=tree,env=flags,stdout=sp.PIPE,stderr=sp.STDOUT,timeout=40)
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
