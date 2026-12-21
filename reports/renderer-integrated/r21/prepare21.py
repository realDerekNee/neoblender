"""Recreate private indices without changing the user index or creating tracking branches."""
from edit21 import *
def table():return {x['name']:x['tree'] for x in csv.DictReader((r/'stages.csv').open())}
def snapshot(parent,new,source,paths):
    prev=table()[parent]
    files=git('diff','--name-only',prev,source,'--',*paths).decode().splitlines()
    if not files: return
    edit(parent,new,{path:(lambda before,path=path:git('show',source+':'+path).decode()) for path in files})
    git('diff','--exit-code',table()[new],source,'--',*paths)
def write(f,header,rows):
    with (r/f).open('w') as out:
        c=csv.writer(out,lineterminator='\n')
        c.writerow(header)
        c.writerows(rows)
def rev(z):return git('rev-parse',z).decode().strip()
if __name__=='__main__':
    prev=r.parent/'r20'
    listing=[];commits=[]
    source=list(csv.DictReader((prev/'branches.csv').open()))
    tip=[rev('origin/'+a['branch']) for a in source[-3:]]
    for i,row in enumerate(source):
        line=row['branch']
        src=rev(row['sha'])
        dest=rev('origin/'+line)
        git('merge-base','--is-ancestor',src,dest)
        ls=git('rev-list','--reverse','--topo-order',src+'..'+dest,*(['--not',tip[1]] if i==14 else [])).decode().splitlines()
        listing.append([line,src,dest,len(ls),'isolated' if ls else 'unchanged'])
        for c in ls:
            dst=git('diff','--binary',c+'^',c,'--','bench','crates')
            pid=git('patch-id','--stable',data=dst).decode().split()
            commits.append([line,c,git('show','-s','--format=%P',c).decode().strip(),pid[0] if pid else '-',git('show','-s','--format=%s',c).decode().strip()])
    write('branches.csv',['branch','prior','sha','new_unique','status'],listing)
    write('commits.csv',['branch','sha','parents','code_patch_id','title'],commits)
    assert git('merge-base',tip[1],tip[2]).decode().strip()==rev('e6d29c43')
    history={a['name']:a for a in csv.DictReader((prev/'stages.csv').open())}

    assert tip[2].startswith('3b7c67c7') and tip[0].startswith('4a2dc6ab') and tip[1].startswith('e9c27808')
    assert [i[3] for i in listing]==[0]*12+[9,1,3]
    stages=[]
    for name,prevname in [('prior','candidate'),('aux','aux')]:
        tree=history[prevname]['tree']
        stages.append((name,'R20-'+prevname,tree))
        (r/'series'/(name+'-overlay.patch')).write_bytes(git('diff','--binary',(r/'base.txt').read_text().strip(),tree,'--','bench','crates'))
    write('stages.csv',['name','commit','tree'],stages)
