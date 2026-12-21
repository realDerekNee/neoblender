"""Make exact disposable Git trees. No checked-out branch or user index is changed."""
from pathlib import Path
import subprocess as sp, os, csv, hashlib, json
r=Path(__file__).resolve().parent
w=Path('.integrate/rr18').resolve()
prior=r.parent/'r17'
def git(*a,**kw): return sp.check_output(['git',*a],**kw).decode().strip()
def rows(f):return list(csv.DictReader(f.open()))
def write(f,z):
    with f.open('w') as fp:
        x=csv.DictWriter(fp,fieldnames=z[0],lineterminator='\n');x.writeheader();x.writerows(z)
assert git('branch','--show-current')=='explore/renderer-integrated'
base=(r/'base.txt').read_text().strip()
assert git('rev-parse','HEAD')==base
prev={a['branch']:a['fetched'] for a in rows(prior/'pending-refs.csv')}
speed='explore/lagging-speed'
scenes='explore/lagging-scenes'
hard=scenes+'-hard'
common=git('rev-parse','66709ca8')
assert git('merge-base',common,'origin/'+scenes)==common
branches=[n for n in prev if not n.startswith('explore/lagging')]+[speed,scenes,hard]
info=[]
for n in branches:
    before=prev.get(n,common)
    if n==hard:
        info.append(dict(branch=n,prior=before,sha='',new='',status='not on origin at discovery'));continue
    sha=git('rev-parse','origin/'+n)
    git('merge-base','--is-ancestor',before,sha)
    count=git('rev-list','--count',before+'..'+sha)
    info.append(dict(branch=n,prior=before,sha=sha,new=count,status='unchanged' if sha==before else 'candidate'))
write(r/'branches.csv',info)
top=rows(prior/'stages.csv')[-1]['tree']
assert top.startswith('22bb78e2')
stages=[dict(name='aux',commit=git('rev-parse','51ef4738'),tree=top)]
changes=[]
env=dict(os.environ,GIT_INDEX_FILE=str(w/'series.index'))
git('read-tree',top,env=env)
def stage(name,branch,sha,paths=()):
    global top
    parent=top
    commit=git('rev-parse',sha)
    patch=sp.check_output(['git','diff','--binary',commit+'^',commit,'--',*paths])
    patchid=git('patch-id','--stable',input=patch).split()[0]
    assert all(z['patch_id']!=patchid for z in changes)
    check=sp.run(['git','apply','--cached','--check','-'],input=patch,env=env,capture_output=True)
    if check.returncode:raise ValueError((name,check.stderr))
    sp.run(['git','apply','--cached','-'],input=patch,env=env,check=True)
    top=git('write-tree',env=env)
    affected=git('diff','--name-only',parent,top).splitlines()
    assert top!=parent
    changes.append(dict(name=name,branch=branch,source=commit,subject=git('show','-s','--format=%s',commit),patch_id=patchid,
                 parent=parent,tree=top,files=' '.join(affected),apply='clean',default='off'))
    stages.append(dict(name=name,commit=commit,tree=top))
for name,c in [('r1emitter','94e80b71'),('r1check','f4ec25d7')]:
    stage(name,speed,c,['crates','bench'])
assert top==json.loads((prior/'builds/auxR1.json').read_text())['tree']
for name,c in [('coverage','79a4157b'),('library','b5673607'),('variance','28c949de')]:
    stage(name,speed,c)
for name,c in [('blocker','887ccdc2'),('pair','7049c2c5'),('world','66709ca8'),('isolation','c530f27a'),('uniform','f559df53'),('bump','51bdc50c'),('camera','0c02129a'),('guide','b517a3d7'),('budget','c189b113'),('seeds','6f182930')]:
    stage(name,scenes,c)
write(r/'stages.csv',stages)
write(r/'changes.csv',changes)
print(len(stages),top)
