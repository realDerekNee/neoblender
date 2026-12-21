"""Independent application of visibility and measurement overlays on the same R20 source."""
from prepare20 import *
p=r.parent/'r19'
for before,name in [('candidate','sensor'),('sensor','visibleSerial')]:
    patch=(p/'series'/(name+'.patch')).read_bytes()
    with tempfile.TemporaryDirectory(dir=w) as home:
        env=dict(os.environ,GIT_INDEX_FILE=home+'/index')
        git('read-tree',table()[before],env=env)
        git('apply','--check','--cached','-',data=patch,env=env)
        git('apply','--cached','-',data=patch,env=env)
        tree=git('write-tree',env=env).decode().strip()
        files=git('diff','--name-only',table()[before],tree).decode().splitlines()
        edit(before,name,{f:(lambda old,f=f:git('show',tree+':'+f).decode()) for f in files})
        assert table()[name]==tree
        assert (r/'series'/(name+'.patch')).read_bytes()==patch
