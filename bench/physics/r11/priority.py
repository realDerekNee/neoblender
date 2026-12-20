"""Complete the fragile cases before the rest. Reuse these receipts unchanged in full runs."""
from drive import Run, lease, footprint, HERE
from compare import OLD, read
import sys


def selection():
    selected=set()
    for base in (OLD,HERE.parent/"r10/measurements"):
        for key in ("r5","r6"):
            for row in read(base/(key+".csv")):
                if row["status"] not in ("pass","black-both") or row["old_r6"]=="strong":
                    selected.add(row["case"])
    return selected


def first(run,keys):
    import random10
    r=random10.runner
    assert r.RENDERER==run.rev and r.WORK==run.work
    cases=r.draw()
    chosen=selection()
    assert chosen<=cases.keys()
    print("priority",len(chosen),"of",len(cases))
    for key in keys:
        assert key in ("r5","r6")
        for stage in ("screen","retry"):
            plan=cases
            if stage=="retry":
                low=r.restored(cases,key,"screen")
                plan={k:dict(cases[k],spp=1024) for k,x in low.items() if x["status"]!="pass"}
            done=r.restored(plan,key,stage)
            todo={k:v for k,v in plan.items() if k in chosen and k not in done}
            if todo: r.measure(r.DATA/key/stage/"fragile.json",key,todo,stage)
            assert set(plan).intersection(chosen)<=r.restored(plan,key,stage).keys()
        random10.cohort_report.proof(cases,key,False)
        lease()


if __name__=="__main__":
    if not __debug__: raise RuntimeError("assertions required")
    lease()
    run=Run(sys.argv[1])
    run.valid()
    footprint()
    first(run,sys.argv[2:] or ("r5","r6"))
    footprint()
