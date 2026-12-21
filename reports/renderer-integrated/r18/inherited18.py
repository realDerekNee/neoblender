from edit18 import *
def port(stage,target,patch):
    stages={x['name']:x['tree'] for x in csv.DictReader((r/'stages.csv').open())}
    with tempfile.TemporaryDirectory(dir=w) as td:
        e=dict(os.environ,GIT_INDEX_FILE=td+'/index')
        git('read-tree',stages[stage],env=e)
        git('apply','--cached','--check',str(patch),env=e)
        git('apply','--cached',str(patch),env=e)
        final=git('write-tree',env=e).decode().strip()
    names=git('diff','--name-only',stages[stage],final).decode().splitlines()
    edit(stage,target,{n:(lambda _,f=n:git('show',final+':'+f).decode()) for n in names})
if __name__=='__main__':
    port('quadratic','cachedTest',r.parent/'r17/cache-layout-test.patch')
    port('cachedTest','cpuGuide',r.parent/'r16/series/14-cpu.patch')
