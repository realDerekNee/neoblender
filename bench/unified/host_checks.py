"""Register this Apple Silicon host once and audit power evidence without changing it."""
import fcntl
import os
from pathlib import Path
import re
import subprocess
import time

from plan import check, checksum, data, write


def laptop(machine):
    return "macbook" in machine["model"].casefold()


def register(path, revision, machine, exe, queue_root, role):
    check(role in ("timing","references"),"invalid registration role")
    root=queue_root.resolve(strict=True)
    check((root/".gpu-queue").is_dir(),"register the shared FIFO root, not a private queue")
    record=dict(revision=revision,role=role,host=machine,blender_path=str(exe.resolve(strict=True)),
                queue_root=str(root),fifo="shared-pid")
    if machine["model"].casefold()=="mac mini":
        client=root/"neoblender-renderer/tools/gpu_lock.py"
        check(client.is_file(),"Mac mini requires its existing shared gpu_lock client")
        record.update(fifo="mini",client=str(client))
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.with_suffix(".owner").open("a") as owner:
        fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if path.exists():
            check(data(path)==record,"host registration is immutable, use a fresh extraction")
        else:
            write(path,record)
    return record


def require(path, revision, machine, exe, role):
    check(path.is_file() and not path.is_symlink(),"run register on this host first")
    doc=data(path)
    check(doc["revision"]==revision and doc["role"]==role and doc["host"]==machine
          and doc["blender_path"]==str(exe.resolve(strict=True)),
          "changed registration, host, role, OS, Blender or OIDN")
    check((Path(doc["queue_root"])/".gpu-queue").is_dir(),"registered FIFO is unavailable")
    check((doc["fifo"]=="mini")==(machine["model"].casefold()=="mac mini"),
          "wrong FIFO client for registered host")
    return doc


def power_status(batt, settings, therm, cpus):
    """Fail closed on unrecognised pmset readings. High Power (2) is not Low Power (1)."""
    check(re.search(r"(?im)^\s*Now drawing from ['\"]AC Power['\"]\s*$",batt) and
          not re.search(r"(?i)\bdischarging\b|Battery Power",batt),"not on AC power")
    modes=re.findall(r"(?im)^\s*(lowpowermode|powermode)\s+(\d+)\s*$",settings)
    check(any(k.lower()=="powermode" for k,v in modes),"unknown AC powermode")
    check(all(value=="0" or (key.lower()=="powermode" and value=="2")
              for key,value in modes),"Low Power Mode enabled or unknown")
    limits={}
    for key,value in re.findall(r"(?im)^\s*['\"]?((?:CPU|GPU)_(?:Speed_Limit|Scheduler_Limit|Available_CPUs))['\"]?\s*=\s*(\d+)",therm):
        key=key.lower()
        count=int(value)
        check(count>=cpus if key=="cpu_available_cpus" else count==100,
              "thermal or performance limit: "+key+"="+value)
        limits[key]=count
    warnings=re.findall(r"(?im)\b(?:thermal|performance)[_ ]+(?:warning(?:[_ ]+level)?|level)\s*(?:=|:|is)\s*([a-z0-9]+)",therm)
    check(all(v.lower() in ("0","normal","nominal","none") for v in warnings),
          "thermal or performance warning")
    check(not re.search(r"(?i)\b(?:serious|critical|throttled|heavy)\b",therm),
          "thermal throttling")
    check(("cpu_speed_limit" in limits or
           re.search("no CPU power status has been recorded",therm,re.I)) and
          (limits or len(warnings)>=2 or
           all(re.search(r"no "+kind+r" warning level has been recorded",therm,re.I)
               for kind in ("thermal","performance"))),"incomplete pmset therm evidence")
    return dict(ac=True,low_power=False,limits=limits)


def ac_settings(raw):
    """Read only the AC section if the active pmset summary omits the mode."""
    ac=re.search(r"(?ims)^\s*AC Power:\s*$\n(.*?)(?=^\s*[^\n]+:\s*$|\Z)",raw)
    check(ac,"AC profile unavailable")
    return ac.group(1)


def validate_sample(entry, machine):
    active=entry["settings"]
    if not re.search(r"(?im)^\s*powermode\s+",active) and "custom" in entry:
        active+="\n"+ac_settings(entry["custom"])
    return power_status(entry["batt"],active,entry["therm"],machine["cpus"])


def poll(meta, stage, machine):
    entry=dict(stage=stage,at=time.time())
    meta.setdefault("power",[]).append(entry)
    for key,command in (("batt",["batt"]),("settings",[]),("therm",["therm"])):
        entry[key]=subprocess.check_output(["/usr/bin/pmset","-g",*command],text=True,
                                           timeout=1.25,env=dict(os.environ,LC_ALL="C"))
    if not re.search(r"(?im)^\s*powermode\s+",entry["settings"]):
        entry["custom"]=subprocess.check_output(["/usr/bin/pmset","-g","custom"],text=True,
                                                timeout=1.25,env=dict(os.environ,LC_ALL="C"))
    entry["status"]=validate_sample(entry,machine)


def check_ticket(receipt, registration):
    check(receipt.get("registration")==checksum(registration),"ticket on a different host or freeze")
    host=registration["host"]
    if not laptop(host):
        return
    evidence=receipt.get("power",[])
    check(len(evidence)>=2 and evidence[0]["stage"]=="before" and evidence[-1]["stage"]=="after"
          and all(x["stage"]=="during" for x in evidence[1:-1]),"missing laptop power evidence")
    times=[x["at"] for x in evidence]
    check(receipt["take"]<=times[0]<=receipt["commands"][0]["start"]
          and receipt["commands"][-1]["end"]<=times[-1]<=receipt["end"]
          and times==sorted(times),"power records do not bracket the ticket")
    for x in evidence:
        check(x["status"]==validate_sample(x,host),
              "power receipt mismatch")


def heading(host):
    return (f'{host["model"]} · {host["chip"]} · macOS {host["os"]} · '
            f'{host["memory_bytes"]/(1<<30):g} GiB · {host["machine"][:12]}')
