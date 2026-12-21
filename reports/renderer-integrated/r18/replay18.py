"""Replay R18 in a private Git index. The live branch, work tree and defaults stay unchanged."""
from edit18 import *
base=(r/'base.txt').read_text().strip()
stages={x['name']:x['tree'] for x in csv.DictReader((r/'stages.csv').open())}
paths=['bench','crates']
assert git('branch','--show-current').strip()==b'explore/renderer-integrated'
assert shutil.disk_usage(w).free>4*2**30
with tempfile.TemporaryDirectory(dir=w) as td:
    env=dict(os.environ,GIT_INDEX_FILE=td+'/verify.index')
    first=r/'series/seed-overlay.patch'
    if not first.exists():
        assert not git('diff','--name-only',base,stages['seeds'],'--','.',':(exclude)bench',':(exclude)crates',':(exclude)reports')
        first.write_bytes(git('diff','--binary',base,stages['seeds'],'--',*paths))
    git('read-tree',base,env=env)
    git('apply','--cached','-',env=env,data=first.read_bytes())
    tip=git('write-tree',env=env).decode().strip()
    rows=[]
    lineage={'seeds':tip}
    for k,parent,want,digest in csv.reader((r/'local.csv').open()):
        patch=(r/'series'/(k+'.patch')).read_bytes()
        assert hashlib.sha256(patch).hexdigest()==digest
        assert want==stages[k]
        if parent not in lineage:continue
        old=lineage[parent]
        git('read-tree',old,env=env)
        git('apply','--check','--cached','-',env=env,data=patch)
        git('apply','--cached','-',env=env,data=patch)
        lineage[k]=git('write-tree',env=env).decode().strip()
    for k,tree in lineage.items():
        for directory in paths:
            code=git('rev-parse',tree+':'+directory).decode().strip()
            if sp.call(['git','cat-file','-e',stages[k]],stderr=sp.DEVNULL)==0:
                assert code==git('rev-parse',stages[k]+':'+directory).decode().strip()
            rows.append([k,stages[k],directory,code])
    receipt=r/'replay.csv'
    if receipt.is_file():
        for line in list(csv.reader(receipt.open()))[1:]:
            assert line in rows
    with receipt.open('w') as fp:
        writer=csv.writer(fp,lineterminator='\n')
        writer.writerow(('stage','measured_tree','directory','code_tree'))
        writer.writerows(rows)
    print('verified',len(lineage),'trees',len(rows),'directories')
