"""Use a temporary Git index. Do not edit the frozen, integration or R13 branches."""
from build import *
import re
G="02a2322edca814db2dafd575682478d4c989eee7"
H="e26e840a11b218a58f54018e180b7b4fcf157e05"
M="crates/neoblender-render/src/metal_pt.metal"
def git(*args,env=None,data=None):
    return sp.check_output(["git",*args],input=data,cwd=R,env=env)
def apply(head,base,extra,label):
    with __import__('tempfile').TemporaryDirectory(dir=U) as td:
        e=dict(os.environ,GIT_INDEX_FILE=str(Path(td)/"index"))
        git("read-tree",head,env=e)
        patch=git("diff","--binary",base,extra,"--","crates",env=e)
        git("apply","--cached","--check","-",env=e,data=patch)
        git("apply","--cached","-",env=e,data=patch)
        blob=git("show",":"+M,env=e)
        tree=git("write-tree","--missing-ok","--prefix=crates/",env=e).decode().strip()
        out=git("diff","--cached","--name-only",head,env=e).decode().splitlines()
        return blob,dict(label=label,head=head,from_rev=base,to_rev=extra,files=out,crates_tree=tree,
            shader=hashlib.sha256(blob).hexdigest(),delta=hashlib.sha256(patch).hexdigest())
def stack(cand,tests=False):
    info=[]
    assert git("rev-parse",cand+("^^" if tests else "^")).decode().strip()==FREEZE
    assert git("rev-parse",G+"^").decode().strip()==H
    for rev in (H,G):
        a,b=apply(rev,FREEZE,cand,"after")
        c,d=apply(cand,FREEZE,rev,"before")
        assert a==c and b["crates_tree"]==d["crates_tree"] and b["files"]==([M,M[:-5]+"rs"] if tests else [M])
        info.extend((b,d))
    if tests:
        save(E/"stack-tests.json",info)
        return
    m=U/"stack"/M
    if not m.exists():
        sys.path.insert(0,str(J.parent/"r10"))
        import project
        project.snapshot(U/"stack",G)
    m.write_bytes(a)
    save(E/"stack.json",info)
    print(info[-2],flush=True)
if __name__=="__main__":stack(sys.argv[1],len(sys.argv)>2)
