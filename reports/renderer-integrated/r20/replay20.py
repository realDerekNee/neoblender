"""Replay R20 in a private Git index. The live branch, work tree and defaults stay unchanged."""
from edit20 import *
base=(r/'base.txt').read_text().strip()
stages={x['name']:x['tree'] for x in csv.DictReader((r/'stages.csv').open())}
paths=['bench','crates']
assert git('branch','--show-current').strip()==b'explore/renderer-integrated'
assert shutil.disk_usage(w).free>4*2**30
with tempfile.TemporaryDirectory(dir=w) as td:
    env=dict(os.environ,GIT_INDEX_FILE=td+'/verify.index')
    rows=[]
    lineage={}
    for start in sorted(f.name.split('-')[0] for f in (r/'series').glob('*-overlay.patch')):
        git('read-tree',base,env=env)
        git('apply','--cached','-',env=env,data=(r/'series'/(start+'-overlay.patch')).read_bytes())
        lineage[start]=git('write-tree',env=env).decode().strip()
    for k,parent,want,digest in csv.reader((r/'local.csv').open()):
        patch=(r/'series'/(k+'.patch')).read_bytes()
        assert hashlib.sha256(patch).hexdigest()==digest
        assert want==stages[k]
        assert parent in lineage
        old=lineage[parent]
        git('read-tree',old,env=env)
        git('apply','--check','--cached','-',env=env,data=patch)
        git('apply','--cached','-',env=env,data=patch)
        lineage[k]=git('write-tree',env=env).decode().strip()
    assert set(lineage)==set(stages)
    for k,tree in lineage.items():
        for directory in paths:
            code=git('rev-parse',tree+':'+directory).decode().strip()
            if sp.call(['git','cat-file','-e',stages[k]],stderr=sp.DEVNULL)==0:
                assert code==git('rev-parse',stages[k]+':'+directory).decode().strip()
            rows.append([k,stages[k],directory,code])
    receipt=r/'replay.csv'
    if receipt.is_file():
        assert list(csv.reader(receipt.open()))[1:]==rows
    else:
      with receipt.open('x') as fp:
        writer=csv.writer(fp,lineterminator='\n')
        writer.writerow(('stage','measured_tree','directory','code_tree'))
        writer.writerows(rows)
    print('verified',len(lineage),'trees',len(rows),'directories')
