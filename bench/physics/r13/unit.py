"""Supplemental narrow Rust and production-exporter tests, all under the inherited ticket."""
import os
from pathlib import Path
import subprocess as sp
import sys

from lineage import D, H, HERE, sha
sys.path.insert(0,str(HERE.parent/"r11"))
from drive import Run,STAGE,lease,dump

if not __debug__: raise RuntimeError("assertions required")
lease()
v=Run(H)
v.valid()
env={k:v for k,v in os.environ.items() if not k.startswith(("NB_","HB_"))}
out={}
for key,args,cwd,count in [
    ("film",[STAGE/"film-tests","film::tests::","--test-threads=1"],v.src,3),
    ("transport",[v.audit/"libtests","r7_","r8_","glass_exit_roulette_","--test-threads=1"],v.src,8),
    ("maps",[sys.executable,"-B","-m","unittest","-v","test_height_fields","test_source_colors"],
     v.work/"exports/next/bench/production",14)]:
    lease()
    r=sp.run(args,env=env,cwd=cwd,stdout=sp.PIPE,stderr=sp.STDOUT,text=True)
    print(key,r.returncode,r.stdout[-250:],flush=True)
    tests=[x.strip() for x in r.stdout.splitlines() if x.strip().endswith(" ... ok")]
    assert r.returncode==0 and len(tests)==count
    out[key]=dict(commit=H,count=count,tests=tests)
    if key!="maps":out[key]["binary"]=sha(Path(args[0]).read_bytes())
dump(D/"unit.json",out)
lease()
