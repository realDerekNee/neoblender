"""A second, complete two-stage product score following the unit-scale fix.

The first build's high-spp renders are an immutable source of Cycles films.
Never replace a low-spp pass with a better score from the other population.
"""
import argparse
from pathlib import Path

from cohort import group
from product import measure, selection
from review3 import decisions, export, load_panel
from review2 import write
import scale3


def adjudicate(root, out, old, new, check=False, source=None):
    p=root/"product"
    low, version=load_panel(p/"screen",new,profile="product",verify=True)
    before, earlier=load_panel(p/"screen",old,profile="product",verify=check)
    original, control=load_panel(p/"retry",old,profile="product",verify=check)
    if (earlier!=control or len(low)!=1000 or
            {k:v for k,(v,_) in low.items()}!={k:v for k,(v,_) in before.items()}):
        raise ValueError("incorrect draw or kernel")
    if source:
        population,_=load_panel(source/"open","shortgap")
        if selection(population)!={k:v for k,(v,_) in before.items()}:
            raise ValueError("draw differs from R2")
    old_rows=list(decisions(before,original))
    export(out,"product",before,original)
    todo={k:dict(v,spp=1024) for k,(v,r) in low.items() if group(r)!="pass"}
    missing={k:v for k,v in todo.items() if k not in original}
    print("matched high draws",len(todo)-len(missing),"additional",len(missing),flush=True)
    if not check:
        scale3.render(root,old,new,"retry",target=False)
    scale3.score(root,old,new,"retry",out,check)
    high, after=load_panel(p/"retry",new,profile="product",verify=True)
    if version!=after or high.keys()!=original.keys():
        raise ValueError("incorrect replay")
    high={k:r for k,r in high.items() if k in todo}
    if missing:
        extra=root/"scale"/"extra"
        if not check:
            measure(extra/"shard-000000",missing,new)
        add, ver=load_panel(extra,new,profile="product",verify=True)
        if ver!=version or missing!={k:v for k,(v,_) in add.items()}:
            raise ValueError("incorrect supplemental inputs")
        high.update(add)
    rows={r["case"]:r for r in decisions(low,high)}
    export(out,"product-after",low,high)
    report=[]
    for unit in ("all","meters","feet","inches","centimeters","millimeters"):
        sample=[r for r in old_rows if unit=="all" or low[r["case"]][0]["units"]==unit]
        item=dict(unit=unit,n=len(sample))
        for label in ("screen","final"):
            a={r["case"] for r in sample if r[label]=="pass"}
            b={r["case"] for r in sample if rows[r["case"]][label]=="pass"}
            item.update({label+"_"+k:v for k,v in
                         dict(before=len(a),after=len(b),gains=len(b-a),losses=len(a-b)).items()})
        print(item,flush=True)
        report.append(item)
    write(out/"product-units.csv",report)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--source",type=Path,help="Validate draw against frozen round two")
    parser.add_argument("--old",default="release5")
    parser.add_argument("--new",default="scaled")
    parser.add_argument("--check",action="store_true")
    a=parser.parse_args()
    adjudicate(a.root,a.out,a.old,a.new,a.check,a.source)
