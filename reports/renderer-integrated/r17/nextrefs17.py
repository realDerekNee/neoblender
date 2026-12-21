"""Read only the fetched refs and apply new deltas to a private, non-checked-out candidate index."""
from r1common import *
from receipts17 import table
import subprocess as sp
space(802)
def git(*args,**opts):
    return sp.check_output(['git',*args],**opts).decode().strip()
assert git('branch','--show-current')=='explore/renderer-integrated'
stopped=False
result=[]
idx=ram/'next17.index'
assert not idx.exists()
env=dict(os.environ,GIT_INDEX_FILE=str(idx))
tree=l.read(r/'builds/auxR1.json')['tree']
git('read-tree',tree,env=env)
for ref in csv.DictReader((r/'branches.csv').open()):
    key=ref['branch']
    was=ref['sha']
    if key=='explore/lagging-speed':was=l.read(r/'builds/speedR1.json')['source']
    now=git('rev-parse','origin/'+key)
    assert git('merge-base',was,now)==was
    pending=git('rev-list','--reverse',was+'..'+now).splitlines()
    for after in pending or [None]:
        row=dict(branch=key,previous=was,fetched=now,commit=after,subject='',tree='',files=0,apply='unchanged',use='none')
        if after:
            p=git('rev-parse',after+'^')
            row.update(subject=git('show','-s','--format=%s',after),files=len(git('diff','--name-only',p,after).splitlines()),
                       use='diagnostic_only' if after.startswith('79a4157b') else 'pending_review',apply='blocked_by_predecessor')
            if not stopped:
                patch=sp.check_output(['git','diff','--binary',p,after])
                probe=sp.run(['git','apply','--check','--cached','-'],input=patch,env=env,capture_output=True)
                if probe.returncode:
                    row['apply']=probe.stderr.decode().strip().replace('\n',' / ')
                    stopped=True
                else:
                    sp.run(['git','apply','--cached','-'],input=patch,env=env,check=True)
                    row.update(apply='clean_index_only',tree=git('write-tree',env=env))
            print(after[:8],row['apply'])
        result.append(row)
table(result,r/'pending-refs.csv')
