"""Run at the integrated worktree root. For every pending commit and conflict, verify the archived history."""
from pathlib import Path
import subprocess as sp,json,csv,hashlib
o=Path(__file__).resolve().parent
def g(*a):return sp.check_output(['git',*a],text=True).strip()
def ancestors(a,b):return sp.run(['git','merge-base','--is-ancestor',a,b]).returncode==0
def table(file,rows):
    with (o/file).open('w') as f:
        w=csv.DictWriter(f,fieldnames=dict.fromkeys(k for row in rows for k in row),lineterminator='\n');w.writeheader();w.writerows(rows)
head=(o/'revision.txt').read_text().strip()
snap=[l.split() for l in (o/'refs.txt').read_text().splitlines()]
old=[l.split() for l in (o/'r11-pending.txt').read_text().splitlines()[1:]]
merged=['d6a37f00',None,'3f07873c','12ad3ac0','762e2ad4',None,'c4846285']
items=[];seen=set();blocks=[];h='e0ae2bcc'
for i,((name,tip,n),(a,base,p,k),m) in enumerate(zip(snap,old,merged),1):
    assert a==name and ancestors(p,tip) and ancestors(tip,head)
    new=g('rev-list','--reverse',h+'..'+tip).splitlines()
    prior=set(g('rev-list',base+'..'+p).splitlines())
    assert len(new)==int(n) and len(prior)==int(k) and prior<=set(new)
    for sha in new:
        assert sha not in seen
        seen.add(sha);items.append(dict(line=name,sha=sha,pending=int(sha in prior),merge=m,subject=g('show','-s','--format=%s',sha)))
    if not m:continue
    assert g('rev-parse',m+'^1')==g('rev-parse',h) and g('rev-parse',m+'^2')==tip
    h=m
    d=o/f'conflicts-{i}'
    for f,rows in json.loads((d/'resolution.json').read_text()).items():
        digest=hashlib.sha256(sp.check_output(['git','show',m+':'+f])).hexdigest()
        for row in rows:
            blocks.append(dict(merge=m,branch=name,path=f,**row,commit_sha256=digest))
assert len(seen)==77 and sum(v['pending'] for v in items)==48 and len(blocks)==273
table('included.csv',items);table('conflicts.csv',blocks)
print(len(seen),'unique;',len(blocks),'hunks;',len(set((v['merge'],v['path']) for v in blocks)),'file conflicts')
