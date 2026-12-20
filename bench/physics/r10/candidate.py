"""Replay R13's isolated directional patch, keeping the baseline read-only."""
import json
import os
import sys
from project import HERE, WORK, ROOT, AUDIT, OUT, REV, sha, compile_probe
PATCH="c865bccadd46fb34dcd4595cec03fd5fd69ec7aa"
STAGE="directional"
if sys.argv[1:2]==["--volume"]:
    sys.argv.pop(1)
    PATCH="9256147e26e8bb8ac96339cf61a170d17d83a148"
    STAGE="separated"
NAME="p"+PATCH[:10]
DEST=OUT/STAGE
PROBE=WORK/(NAME+"-probe")


# The remote fuzz harness loads a separate, pinned copy of accept.py and
# changes directory. Run the local gate suite before importing that harness.
# exec keeps the same child PID and FIFO ownership for the next stage.
if __name__=="__main__" and sys.argv[1:2]==["gates"]:
    import checks
    assert (AUDIT/(NAME+".sha")).read_text().strip()==PATCH
    checks.gates(NAME,DEST)
    checks.scan(NAME,DEST)
    if len(sys.argv)>2:
        os.execv(sys.executable,[sys.executable,"-u",str(HERE/"candidate.py"),*(["--volume"] if STAGE=="separated" else []),*sys.argv[2:]])
    sys.exit(0)


import random10
from random10 import runner, cohort_report
sys.path.insert(0,str(HERE))

def configure():
    assert sha(WORK/"probe/instrument.rs")==sha(PROBE/"crates/neoblender-render/examples/audit10.rs")
    runner.RENDERER=PATCH
    runner.BIN=AUDIT/NAME
    runner.DATA=cohort_report.DATA=WORK/STAGE
    cohort_report.OUT=DEST
    DEST.mkdir(exist_ok=True,parents=True)
    sig=runner.signature()
    assert sig["renderer"]==PATCH and sig[NAME]==sha(AUDIT/NAME)
    return sig


if __name__=="__main__":
    if sys.argv[1:]==["build"]:
        compile_probe(PATCH,PROBE,AUDIT/NAME)
    sig=configure()
    for mode in sys.argv[1:]:
        if mode=="check" or mode=="build":
            print("candidate",len(runner.draw()),sig[NAME])
        elif mode in ("r5","r6"):
            random10.run(mode)
        elif mode=="extra":
            import recheck
            groups={k:recheck.selected(k) for k in ("r5","r6")}
            recheck.OUT=DEST
            (DEST/"source.json").write_text(json.dumps(dict(hash={NAME:sig[NAME]},renderer=PATCH,base=REV),indent=2)+"\n")
            for key,plan in groups.items(): recheck.run(key,plan)
        elif mode=="report":
            import compare
            compare.REV,compare.PROBE,compare.OUT=PATCH,NAME,DEST
            for key in ("r5","r6"):
                compare.compare(key,DEST)
            compare.checks(DEST)
        else:
            raise ValueError(mode)
