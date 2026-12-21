"""Create an isolated successor to the indicated tree. The live index is never used."""
import os,sys,csv,tempfile,shutil,subprocess as sp,hashlib
from pathlib import Path
r=Path(__file__).resolve().parent
w=Path('.integrate/rr19').resolve()
def git(*a,data=None,env=None):return sp.check_output(['git',*a],input=data,env=env)
def rep(s,a,b,count=1):
    assert s.count(a)==count,(a,s.count(a),count)
    return s.replace(a,b)
def edit(parent,stage,edits):
    assert git('branch','--show-current').strip()==b'explore/renderer-integrated'
    assert shutil.disk_usage(w).free>8*2**30
    stages={x['name']:x['tree'] for x in csv.DictReader((r/'stages.csv').open())}
    base=stages[parent]
    with tempfile.TemporaryDirectory(dir=w) as td:
        e=dict(os.environ,GIT_INDEX_FILE=td+'/index')
        git('read-tree',base,env=e)
        for path,change in edits.items():
            before=git('show',base+':'+path).decode() if git('ls-tree',base,'--',path) else ''
            new=change(before)
            assert new!=before
            blob=git('hash-object','-w','--stdin',data=new.encode()).strip().decode()
            git('update-index','--add','--cacheinfo','100644,'+blob+','+path,env=e)
        tree=git('write-tree',env=e).decode().strip()
        git('diff','--check',base,tree)
        patch=git('diff','--binary',base,tree)
        git('read-tree',base,env=e)
        git('apply','--check','--cached','-',env=e,data=patch)
        git('apply','--cached','-',env=e,data=patch)
        assert tree==git('write-tree',env=e).decode().strip()
        print(parent,stage,tree)
        if stage in stages:
            assert stages[stage]==tree
            return
        (r/'series').mkdir(exist_ok=True)
        (r/'series'/(stage+'.patch')).write_bytes(patch)
        with (r/'stages.csv').open('a') as fp:fp.write(f'{stage},local-{parent},{tree}\n')
        with (r/'local.csv').open('a') as fp:fp.write(f'{stage},{parent},{tree},{hashlib.sha256(patch).hexdigest()}\n')
