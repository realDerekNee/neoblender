"""Recreate private indices without changing the user index or creating tracking branches."""
from edit19 import *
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
    old=['351158b8','362d9d26','6e4a5f63']
    tip=['7bf87cd3','455863b0','157f149c']
    listing=[]
    commits=[]
    for i,row in enumerate(csv.DictReader((r.parent/'r18/branches.csv').open())):
        line=row['branch']
        src=rev(row['sha'] if i<12 else old[i-12])
        dest=rev('origin/'+line if i<12 else tip[i-12])
        ls=git('rev-list','--reverse','--topo-order',src+'..'+dest,*(['--not',tip[1]] if i==14 else [])).decode().splitlines()
        listing.append([line,src,dest,len(ls),'isolated' if ls else 'unchanged'])
        for c in ls:
            dst=git('diff','--binary',c+'^',c,'--','bench','crates')
            pid=git('patch-id','--stable',data=dst).decode().split()
            commits.append([line,c,git('show','-s','--format=%P',c).decode().strip(),pid[0] if pid else '-',git('show','-s','--format=%s',c).decode().strip()])
    write('branches.csv',['branch','prior','sha','new_unique','status'],listing)
    write('commits.csv',['branch','sha','parents','code_patch_id','title'],commits)
    assert git('merge-base',tip[1],tip[2]).decode().strip()==rev(tip[1])
    # Do not drop the local diagnostic or timing protections when porting remote commits.
    product=['bench/core/emitter_smoke.py','crates/neoblender-render/build.rs','crates/neoblender-render/src/metal_pt.rs']
    stage='root'
    for c,name in [('fc8f3541','borrow'),('9cecf4a9','emitter'),('2ae36d9c','compiler')]:
        snapshot(stage,name,c,product)
        stage=name
    project=['bench/huge','crates/neoblender-render/src/huge','crates/neoblender-render/src/material_nodes.rs','crates/neoblender-render/src/material_nodes.metal']
    project+=['bench/integrated/'+f for f in ('UNIFORM_CAMERA.md','check_instance_queries.py','instance_query_fixture.py','paired_instance.py','release_policy.py','test_paired_instance.py')]
    snapshot('compiler','scene3','14a9719e',project)
    snapshot('scene3','policy','455863b0',project)
    snapshot('compiler','fusion','9987a6d3',project)
    snapshot('fusion','filter','26ebaff4',project)
    snapshot('filter','candidate','157f149c',project)
    git('diff','--exit-code',table()['candidate'],'7bf87cd3','--',*product)
    # Non-wavefront cost isolation only. No sample, shader, guide, tile or scheduling changes elsewhere.
    edit('older','loose',{'crates/neoblender-render/src/huge/instanced.rs':lambda x:rep(x,'(65_536u32 / w / group).clamp(1, h)','h')})
    for name in ('root','aux','older'):
        (r/'series'/(name+'-overlay.patch')).write_bytes(git('diff','--binary',(r/'base.txt').read_text().strip(),table()[name],'--','bench','crates'))
