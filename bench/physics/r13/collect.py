"""Validate batch receipts while the R13 scratch files still exist and copy the official evidence."""
import shutil
import sys

from lineage import HERE,D,H,F,PREV
sys.path.insert(0,str(HERE.parent/"r11"))
from verify import validate,gates,OLD,R10
from drive import Run,OUTPUT,dump,sha
from compare import js

FIVE=OUTPUT/"5603fd1edb9e"
PRIMARY=("build.json","probe.json","white.txt","checks.csv","needle.csv","cycles.csv",
         "energy.csv","summary.csv","nodes.csv","scan.csv")


def collect(keys):
    v=Run(H)
    b=v.valid()
    assert js(PREV/"build.json")["commit"]==F
    prior=js(FIVE/"build.json")
    assert b["binaries"][v.name]==prior["binaries"]["p5603fd1edb"]
    assert b["metallib_sha256"]==prior["metallib_sha256"]
    main=D/"main"
    main.mkdir(exist_ok=True)
    items=list(PRIMARY)
    out=dict(commit=H,base=F,five=prior["commit"],gates=gates(v.outputs))
    for key in keys:
        assert key in ("r5","r6")
        result=validate(v,key,{"freeze":PREV,"five":FIVE,"R9":OLD,"R10_repaired":R10/"separated"})
        assert result["screen_Cycles_matches_R9"]==1000
        result["input_csv"]={name:sha(folder/(key+".csv")) for name,folder in [("freeze",PREV),("five",FIVE)]}
        out[key]=result
        items.extend(p.name for p in v.outputs.glob(key+"*") if p.is_file())
        print(key,result["final"],"vs freeze",result["freeze"])
    for f in items:
        shutil.copyfile(v.outputs/f,main/f)
    if set(keys)=={"r5","r6"}:dump(main/"validation.json",out)
    print("copied",len(items),"checked files")


if __name__=="__main__":
    if not __debug__: raise RuntimeError("assertions required")
    collect(sys.argv[1:] or ["r5","r6"])
