"""Build independent patches and check their compositions without changing HEAD."""
import json
from itertools import permutations
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from project import REV, ROOT, OUT, sha, WORK


def git(*args,env=None):
    return subprocess.check_output(["git",*args],cwd=ROOT,env=env)


def ref(name):
    return git("rev-parse","--verify",name).decode().strip()


def export(target,port,folder):
    target=ref(target)
    port=ref(port)
    folder.mkdir(exist_ok=True,parents=True)
    WORK.mkdir(exist_ok=True,parents=True)
    source="crates/neoblender-render/src/metal_pt.metal"
    paths=[s for s in git("diff","--name-only",REV,port,"--","crates").decode().splitlines()]
    assert source in paths and all(s.startswith("crates/neoblender-render/") for s in paths)
    bygroup={"directional":[source],"nodes":[s for s in paths if s!=source]}
    volume="9256147e26e8bb8ac96339cf61a170d17d83a148"
    end=port
    if port==volume:
        end=ref(port+"^")
        bygroup["volume"]=[source,"crates/neoblender-render/src/metal_pt.rs"]
    result={"integrated":target,"tested":REV,"port":port,"files":bygroup,"sha256":{},"trees":{}}
    for name,files in bygroup.items():
        p=folder/("r10-"+name+".patch")
        a,b=(end,port) if name=="volume" else (REV,end)
        p.write_bytes(git("diff","--full-index","--no-color","--binary",a,b,"--",*files))
        result["sha256"][p.name]=sha(p)
    for order in permutations(bygroup):
        with tempfile.TemporaryDirectory(dir=WORK) as d:
            env=dict(os.environ,GIT_INDEX_FILE=str(Path(d)/"index"))
            git("read-tree","--prefix=crates/",target+":crates",env=env)
            for name in order:
                p=folder/("r10-"+name+".patch")
                git("apply","--check","--cached",str(p),env=env)
                git("apply","--cached",str(p),env=env)
            tree=git("write-tree","--prefix=crates/",env=env).decode().strip()
            result["trees"]["+".join(order)]=tree
            if ref(REV+":crates")==ref(target+":crates"):
                assert tree==ref(port+":crates")
    assert len(set(result["trees"].values()))==1
    print(target,port,result["trees"])
    (folder/"applicability.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    export(sys.argv[1],sys.argv[2],Path(sys.argv[3]).resolve())
