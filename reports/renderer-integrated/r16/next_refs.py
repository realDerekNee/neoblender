"""Preflight new upstream snapshots without checkout, merging into the branch, or changing any runnable tree."""
from pathlib import Path
import csv,subprocess
r=Path(__file__).resolve().parent
def git(*args):
    return subprocess.check_output(['git',*args],text=True).strip()
def rows(name):
    with (r/name).open() as f:return list(csv.DictReader(f))
def save(name,items):
    with (r/name).open('w') as f:
        out=csv.DictWriter(f,fieldnames=list(items[0]),lineterminator='\n')
        out.writeheader()
        out.writerows(items)
def stable(data):
    return subprocess.check_output(['git','patch-id','--stable'],input=data).decode().split()[0]
def pid(rev):
    return stable(subprocess.check_output(['git','diff','--binary',rev+'^',rev]))
def preview(a,b):
    t=subprocess.run(['git','merge-tree','--write-tree','--name-only','--no-messages',a,b],capture_output=True,text=True)
    assert t.returncode in (0,1),t.stderr
    tree,*conflicts=t.stdout.strip().splitlines()
    return tree,'|'.join(conflicts)
def main():
    head=git('rev-parse','HEAD')
    new=[]
    for b in rows('branches.csv'):
        now=git('rev-parse','origin/'+b['branch'])
        new.append(dict(branch=b['branch'],measured_snapshot=b['sha'],later_snapshot=now,
                   ahead=int(git('rev-list','--count',b['sha']+'..'+now)),behind=int(git('rev-list','--count',now+'..'+b['sha']))))
    save('regular-refs.csv',new)
    stage={x['name']:x for x in rows('stages.csv')}
    patches={stable((r/'series'/x['patch']).read_bytes()):x['to'] for x in rows('series.csv')}
    # Hash original commits before the review copy's whitespace-only context normalization.
    patches.update({pid(e['source']):n for n,e in stage.items() if n!='base' and len(e['source'])==40})
    other=dict()
    for line in (r/'lagging-remote.txt').read_text().splitlines():
        oid,name=line.split()
        name=name.removeprefix('refs/heads/')
        assert git('rev-parse','origin/'+name)==oid
        other[name]=oid
    trial=[]
    items=[]
    paths={}
    for name in ('explore/lagging-scenes','explore/lagging-speed'):
        tip=other[name]
        base=git('merge-base',head,tip)
        tree,collide=preview(head,tip)
        trial.append(dict(left=head,right=tip,base=base,virtual_tree=tree,conflicts=collide))
        paths[name]=set(git('diff','--name-only',base,tip).splitlines())
        for rev in git('rev-list','--reverse','--topo-order',base+'..'+tip).splitlines():
            sid=pid(rev)
            duplicate=patches.get(sid,'')
            if duplicate:
                ref=stage[duplicate]['source']
                if len(ref)==40:assert pid(ref)==sid
            paths_changed=git('diff','--name-only',rev+'^',rev).splitlines()
            items.append(dict(branch=name,rev=rev,patch=sid,overlap=duplicate,
                              files='|'.join(paths_changed),subject=git('show','-s','--format=%s',rev)))
    a,b=other['explore/lagging-scenes'],other['explore/lagging-speed']
    tree,conflicts=preview(a,b)
    trial.append(dict(left=a,right=b,base=git('merge-base',a,b),virtual_tree=tree,conflicts=conflicts))
    save('next-previews.csv',trial)
    save('next-candidates.csv',items)
    print('Snapshot drift',[(b['branch'],b['ahead'],b['behind']) for b in new if b['ahead'] or b['behind']])
    print('MacBook',len(items),'commits, duplicates',[(e['rev'][:8],e['overlap']) for e in items if e['overlap']])
    print('Touched on both lines',sorted(set.intersection(*paths.values())))
    print('Conflicts',[e['conflicts'] for e in trial])
if __name__=='__main__':main()
