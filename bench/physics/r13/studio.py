"""Collect timestamps for finished audit jobs, including the separately held production controls."""
from datetime import datetime
from pathlib import Path
import json
import os
import platform
import re
import subprocess as sp
from zoneinfo import ZoneInfo

from lineage import D,H,HERE

LOG=Path(os.environ["U"])/"log"
LOCAL=ZoneInfo("America/Los_Angeles")
TPE=ZoneInfo("Asia/Taipei")
LABELS=("gates r5 r6 integrate stages012 stages3456 guard-gates unit chunk-steps "
        "r5-screen r5-final r5-seeds r6-screen r6-final r6-seeds").split()


def stamp(d):
    return d.astimezone(TPE).replace(microsecond=0).isoformat()


def record():
    model,chip,ram=sp.check_output(["sysctl","-n","hw.model","machdep.cpu.brand_string","hw.memsize"],
                                   text=True).splitlines()
    assert model=="Mac17,14" and platform.machine()=="arm64"
    result=dict(candidate=H,model=model,chip=chip,ram_bytes=int(ram),platform=platform.mac_ver()[0],
                architecture=platform.machine(),timezone="Asia/Taipei",
                lease="bench/physics/r11/lease.sh and gpu_fifo.py for Cycles CPU and Metal",
                checkpoint_scope="target/r11 + bench/physics/r11, including the build cache",
                checkpoints="Log timestamps reflect first reported checkpoint and last log write, excluding queueing.",
                jobs={})
    checkpoints=[]
    for label in LABELS:
        path=LOG/("stack13-"+label+".log")
        text=path.read_text()
        assert text and not any(x in text for x in ("Traceback","Metal retry","Metal unavailable")),label
        end=datetime.fromtimestamp(path.stat().st_mtime,LOCAL)
        data=dict(last_write=stamp(end))
        sizes=re.findall(r"(?m)^(\d\d:\d\d:\d\d) working bytes (\d+) available (\d+)",text)
        if sizes:
            h,m,s=map(int,sizes[0][0].split(":"))
            begin=end.replace(hour=h,minute=m,second=s,microsecond=0)
            assert begin<=end
            data["first_checkpoint"]=stamp(begin)
            data["working_bytes"]=[int(x[1]) for x in sizes]
            data["available_bytes"]=[int(x[2]) for x in sizes]
            checkpoints+=data["working_bytes"]
        if label in ("r5","r6"):
            assert label+" screen pending 1000" in text
            n=json.loads((D/"main/validation.json").read_text())[label]["retries"]
            assert f"{label} retry pending {n}" in text
        if label.startswith(("r5-","r6-")):assert "wrote "+label+"-0 " in text
        if label.startswith("stages"):
            for n in label[6:]:assert f"done {n} " in text
        result["jobs"][label]=data
    for p in list(LOG.glob("build-*.log"))+[LOG/"chunk-build-metallib.log"]:
        checkpoints.extend(map(int,re.findall(r"working bytes (\d+)",p.read_text())))
    result["max_checkpoint_bytes"]=max(checkpoints)
    assert max(checkpoints)<2450000000
    for label in ("audit_tables","isolated_checkout"):
        path=HERE if label=="audit_tables" else Path(os.environ["A"])
        result[label+"_bytes"]=1024*int(sp.check_output(["du","-sk",path],text=True).split()[0])
    (D/"studio.json").write_text(json.dumps(result,indent=2)+"\n")
    print(len(LABELS),"complete tickets",max(checkpoints),"bytes",model,chip)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("assertions required")
    record()
