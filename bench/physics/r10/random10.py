"""Run a frozen R9 cohort profile, each GPU command in the inherited FIFO lease."""
import csv, json, os, sys, shutil
from pathlib import Path
from project import HERE, WORK, R9, ARCH, REV, OUT, ROOT, PROBE, AUDIT, sha

sys.path.insert(0,str(R9))
import prepare
prepare.RENDERER=REV
prepare.WORK=WORK
import campaign as runner
runner.BIN=AUDIT/PROBE
runner.DATA=WORK/"batches"
original_signature=runner.signature


def signature():
    return dict(**original_signature(),audit_driver=sha(Path(__file__)),builder=sha(HERE/"project.py"))


runner.signature=signature
import cohort_report
cohort_report.OUT=OUT


def run(key):
    runner.check_lease()
    cases=runner.draw()
    if shutil.disk_usage(WORK).free<900_000_000:
        raise RuntimeError("insufficient space for the paired render")
    for stage,size in (("screen",500),("retry",500)):
        plan=cases
        if stage=="retry":
            low=runner.restored(cases,key,"screen")
            assert low.keys()==cases.keys()
            plan={k:dict(v,spp=1024) for k,v in cases.items() if low[k]["status"]!="pass"}
        done=runner.restored(plan,key,stage)
        todo=[k for k in plan if k not in done]
        print(key,stage,"pending",len(todo),flush=True)
        for i in range(0,len(todo),size):
            group={k:plan[k] for k in todo[i:i+size]}
            runner.measure(runner.DATA/key/stage/(todo[i]+".json"),key,group,stage)
        assert runner.restored(plan,key,stage).keys()==plan.keys()
    cohort_report.proof(cases,key,True)


if __name__=="__main__":
    if sys.argv[1]=="check":
        src=WORK/"probe/crates/neoblender-render/examples/audit10.rs"
        dest=WORK/"probe/instrument.rs"
        if not dest.exists(): shutil.copyfile(src,dest)
        assert sha(src)==sha(dest)
        print("cases",len(runner.draw()),"signature",signature())
    elif sys.argv[1]=="report":
        for key in sys.argv[2:] or ("r5","r6"):
            cohort_report.proof(runner.draw(),key,True)
    else:
        for key in sys.argv[1:]:
            assert key in ("r5","r6")
            run(key)
