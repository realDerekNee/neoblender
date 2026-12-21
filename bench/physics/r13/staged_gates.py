"""One lease for a small set of adjacent commits. Reload harness globals between snapshots."""
import importlib
import json
from pathlib import Path
import sys

from lineage import D, HERE
sys.path.insert(0,str(HERE.parent/"r11"))
from drive import Run,footprint,lease


def check(step):
    lease()
    origin=json.loads((D/"source.json").read_text())["steps"][step]
    v=Run(origin["commit"])
    v.valid()
    import checks
    importlib.reload(checks)
    assert checks.WORK==v.work and checks.AUDIT==v.audit and checks.REV==v.rev
    v.gates(False)
    if step in (0,1,2,3,4,5,6): checks.scan(v.name,v.outputs)
    print("done",step,v.rev,flush=True)
    lease()


if __name__=="__main__":
    if not __debug__: raise RuntimeError("assertions required")
    footprint()
    for step in sys.argv[1:]: check(int(step))
    footprint()
