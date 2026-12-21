"""Build an immutable R17 proposal chain using a private Git index. Never touch the worktree."""
import csv,os,subprocess as sp,hashlib,sys
from pathlib import Path
r=Path(__file__).resolve().parent
w=Path('.integrate/rr17').resolve()
def git(*cmd,env=None):return sp.check_output(['git',*cmd],env=env,text=True).strip()
def save(n,rows):
    with (r/n).open('w') as f:
        z=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        z.writeheader()
        z.writerows(rows)
def patch(rev):return sp.check_output(['git','diff','--binary',rev+'^',rev])
def pid(data):return sp.check_output(['git','patch-id','--stable'],input=data).decode().split()[0]
def rows(f):return list(csv.DictReader((r.parent/'r16'/f).open()))
b=(r/'base.txt').read_text().strip()
assert git('branch','--show-current')=='explore/renderer-integrated'
git('merge-base','--is-ancestor',b,'HEAD')
prev={x['branch']:x['later_snapshot'] for x in rows('regular-refs.csv')}
prev.update({name.split('refs/heads/')[1]:rev for rev,name in [line.split() for line in (r.parent/'r16/lagging-remote.txt').read_text().splitlines()]})
new={}
branches=[]
conflicts=[]
for branch,old in prev.items():
    sha=git('rev-parse','origin/'+branch)
    new[branch]=sha
    p=sp.run(['git','merge-tree','--write-tree','--name-only','--no-messages',b,sha],capture_output=True,text=True)
    assert p.returncode in (0,1)
    tree,*files=p.stdout.splitlines()
    for x in files:conflicts.append(dict(branch=branch,path=x,decision='Keep integrated path. No new merge of historical branch.'))
    branches.append(dict(branch=branch,old=old,sha=sha,ahead=git('rev-list','--count',old+'..'+sha),conflicts=len(files),preview=tree))
save('branches.csv',branches);save('conflicts.csv',conflicts)
stages=[dict(name='base',source=b,tree=git('rev-parse',b+'^{tree}'))]
env=dict(os.environ,GIT_INDEX_FILE=str(w/'preview.index'))
git('read-tree',b,env=env)
edges=[]
names={'lagging-speed':'transmission tests clock directional emit',
       'lagging-scenes':'sparse queries world filters grouped oidn packed interior bins coords sky reflection opacity aux'}
for branch,order in names.items():
    tip=new['explore/'+branch]
    commits=git('rev-list','--reverse','--topo-order',b+'..'+tip).splitlines()
    assert len(commits)==len(order.split()),(branch,len(commits))
    for name,c in zip(order.split(),commits,strict=True):
        data=patch(c)
        which={'transmission':'87256bb7','tests':'d9761396'}.get(name)
        if which:assert pid(data)==pid(patch(which))
        sp.run(['git','apply','--cached','--whitespace=error','-'],input=data,env=env,check=True)
        tree=git('write-tree',env=env)
        edges.append(dict(branch=branch,stage=name,parent=stages[-1]['name'],commit=c,patch_id=pid(data),dup=which or '',
              tree=tree,subject=git('show','-s','--format=%s',c)))
        stages.append(dict(name=name,source=c,tree=tree))
assert len(stages)==20 and len({z['tree'] for z in stages})==20
save('stages.csv',stages);save('series.csv',edges)
print(len(conflicts),'historical conflicts;',len(edges),'isolated edges, no new conflicts;',stages[-1]['tree'])
