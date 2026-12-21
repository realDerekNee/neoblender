"""Recreate private indices without changing the user index or creating tracking branches."""
from edit20 import *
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
    prev=r.parent/'r19'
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
    assert git('merge-base',tip[1],tip[2]).decode().strip()==rev(tip[1])
    history={a['name']:a for a in csv.DictReader((prev/'stages.csv').open())}
    stages=[]
    for name in ['older','aux','s79','s2a','prior','oldVis','oldDensity','oldExact']:
        x=history[dict(prior='candidate',oldVis='visibleSerial',oldDensity='density',oldExact='exactOff').get(name,name)]
        tree=x['tree']
        stages.append((name,'R19-'+x['name'],tree))
        if name not in ['s79','s2a']:
            (r/'series'/(name+'-overlay.patch')).write_bytes(git('diff','--binary',(r/'base.txt').read_text().strip(),tree,'--','bench','crates'))
    write('stages.csv',['name','commit','tree'],stages)
    def static(s):
        a=s.index('        let rows = ((1 << 17)')
        b=s.index('    }',a)
        s=s[:a]+'        let _ = paths_per_row;\n        Self { capacity, rows:capacity }\n'+s[b:]
        a=s.index('        if !gpu_ms.is_finite()')
        b=s.index('\n    }',a)
        return s[:a]+'        let _ = (rows,gpu_ms);\n'+s[b:]
    edit('prior','fixed',{'crates/neoblender-render/src/huge/instanced/bands.rs':static})
