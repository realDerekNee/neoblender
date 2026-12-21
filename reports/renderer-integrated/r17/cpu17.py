"""Apply only the separately reviewed CPU correction to the candidate in a disposable index."""
from common17 import *
import subprocess as sp
index=w/'cpu17.index'
env=dict(os.environ,GIT_INDEX_FILE=str(index))
def git(*args):
    return sp.check_output(['git',*args],env=env).decode().strip()
patch=r.parent/'r16/series/14-cpu.patch'
assert l.digest(patch)=='3335f72d0c117e1a452a356d2eab30299d9987cfa1094072cb2aa3807eea5013'
git('read-tree',stages['aux'])
git('apply','--cached',str(patch))
tree=git('write-tree')
assert set(git('diff','--name-only',stages['aux'],tree).splitlines())<={'crates/neoblender-render/src/pathtracer.rs','crates/neoblender-render/src/pathtracer/prepared.rs'}
(r/'cpu-tree.txt').write_text(tree+'\n')
stages['cpucheck']=tree
sys.argv[1:]=['cpucheck']
exec(compile((r/'bisect-build.py').read_text(),'bisect-build.py','exec'))
