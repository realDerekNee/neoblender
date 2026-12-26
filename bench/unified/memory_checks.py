"""macOS memory receipts for timed *pairs*. Never reclaim memory or signal other applications."""
from contextlib import contextmanager
import ctypes as ct
from pathlib import Path
import re
import subprocess
import threading
import time

from plan import check, checksum, data, digest, write

GIB=1<<30
NORMAL=1
INTERVAL=.020
PAIR=re.compile(r"(.+)-(\d{3})-pair(\d+)")
LIB=ct.CDLL(None,use_errno=True)


class Discard(RuntimeError):
    """Only a measured memory fault on an otherwise uncontested pair can be retried."""


class Insufficient(RuntimeError):
    pass


def pressure():
    level=ct.c_int()
    size=ct.c_size_t(ct.sizeof(level))
    rc=LIB.sysctlbyname(b"kern.memorystatus_vm_pressure_level",ct.byref(level),ct.byref(size),None,0)
    check(rc==0 and size.value==ct.sizeof(level) and level.value>0,"memory pressure unavailable")
    return level.value


def snapshot():
    level=pressure()
    vm=subprocess.check_output(["/usr/bin/vm_stat"],text=True,timeout=1.5)
    line=re.findall(r"(?m)^Swapouts:\s*([0-9]+)\.?\s*$",vm)
    check(len(line)==1,"vm_stat Swapouts unavailable")
    return dict(at=time.time(),pressure=level,swapouts=int(line[0]))


def usage(pid):
    # Darwin rusage_info_v4 ri_phys_footprint and ri_lifetime_max_phys_footprint.
    buf=(ct.c_uint64*64)()
    if LIB.proc_pid_rusage(pid,4,buf):
        return None
    return buf[9],max(buf[9],buf[30])


def group(pgid):
    # The Blender compositor can spawn one or more instanced renderers.
    # They stay in the new process group owned by this command.
    pids=(ct.c_int*512)()
    count=LIB.proc_listpgrppids(pgid,pids,ct.sizeof(pids))
    check(count>=0 and not pids[-1],"unable to enumerate renderer process group")
    return {pid for pid in pids if pid>0}|{pgid}


def compilers():
    total=0
    table=subprocess.check_output(["ps","-ax","-o","pid=,rss=,comm="],text=True,timeout=1.5)
    for line in table.splitlines():
        fields=line.split(None,2)
        if len(fields)==3 and Path(fields[2]).name=="MTLCompilerService":
            phys=usage(int(fields[0]))
            total+=max(int(fields[1])*1024,phys[0] if phys else 0)
    return total


def limits(label,tag):
    spring=PAIR.fullmatch(label).group(1)=="spring" and tag=="cycles"
    return (28*GIB,30*GIB) if spring else (24*GIB,27*GIB)


def reason(label,doc):
    if doc["before"]["pressure"]!=NORMAL or doc["non_normal"]:
        return "memory pressure"
    if "after" in doc:
        if doc["after"]["pressure"]!=NORMAL:
            return "memory pressure"
        delta=doc["after"]["swapouts"]-doc["before"]["swapouts"]
        check(delta>=0,"Swapouts counter reset")
        if delta>0:
            return "Swapouts increased"
    for tag,row in doc["workers"].items():
        process,total=limits(label,tag)
        if row["peak"]>process or row["combined"]>total:
            return tag+" footprint limit"
    return None


def validate(receipt):
    doc=receipt["memory"]
    label=receipt["ticket"]
    check(PAIR.fullmatch(label) and not reason(label,doc) and doc["samples"]>=1
          and doc["compiler_samples"]>=1 and not doc.get("error"),"unusable memory evidence")
    commands=receipt["commands"]
    check(receipt["take"]<=doc["before"]["at"]<=commands[0]["start"]
          and commands[-1]["end"]<=doc["after"]["at"]<=receipt["end"],
          "pressure evidence does not bracket timed commands")
    tags=[c["log"].removesuffix(".log") for c in commands]
    check(tags in (["cycles","post"],["cycles","native"]) and set(doc["workers"])==set(tags),
          "missing paired footprints")
    for tag,cmd in zip(tags,commands):
        row=doc["workers"][tag]
        peaks=row["by_pid"]
        check(row["pid"]==cmd["pid"] and peaks.get(str(cmd["pid"]),0)>0 and
              0<row["peak"]==max(peaks.values())<=row["combined"] and
              row["samples"]>0 and row["limits"]==list(limits(label,tag)),
              "missing process footprint or wrong limit")
        if tag=="post":
            check(len(peaks)>=2,"instanced child footprint missing")


class Monitor:
    def __init__(self,receipt):
        self.label=receipt["ticket"]
        self.doc=dict(workers={},samples=0,non_normal=None,compiler_samples=0,compiler_peak=0)
        receipt["memory"]=self.doc
        self.stopped=threading.Event()
        self.active=None
        self.compiler=0
        self.next_compiler=0.
        self.thread=threading.Thread(target=self._loop,name="paired-memory")

    def observe(self):
        level=pressure()
        self.doc["samples"]+=1
        if level!=NORMAL and not self.doc["non_normal"]:
            self.doc["non_normal"]=dict(at=time.time(),level=level)
        if time.monotonic()>=self.next_compiler:
            self.compiler=compilers()
            self.doc["compiler_samples"]+=1
            self.doc["compiler_peak"]=max(self.compiler,self.doc["compiler_peak"])
            self.next_compiler=time.monotonic()+.5
        row=self.active
        if row is None:
            return
        current=0
        for pid in group(row["pid"]):
            usage_info=usage(pid)
            if not usage_info:
                continue  # exited between enumeration and proc_pid_rusage
            size,peak=usage_info
            current+=size
            if peak:
                row["by_pid"][str(pid)]=max(row["by_pid"].get(str(pid),0),peak)
                row["peak"]=max(row["peak"],peak)
        row["samples"]+=1
        row["combined"]=max(row["combined"],max(current,row["peak"])+self.compiler)

    def _loop(self):
        try:
            while not self.stopped.wait(INTERVAL):
                self.observe()
        except Exception as exc:
            self.doc["error"]=str(exc) or type(exc).__name__

    def attach(self,tag,pid):
        check(tag in ("cycles","native","post"),"unexpected timed process")
        row=dict(pid=pid,peak=0,combined=0,by_pid={},samples=0,limits=list(limits(self.label,tag)))
        self.doc["workers"][tag]=row
        self.active=row

    def check(self):
        check("error" not in self.doc,"memory probe failed: "+self.doc.get("error",""))
        why=reason(self.label,self.doc)
        if why:
            self.doc["reason"]=why
            raise Discard(why)

    def wait(self,proc,timeout):
        # Keep the caller's existing competition interval. Abort only this
        # child group via Ticket.call's existing cleanup path.
        deadline=time.monotonic()+timeout
        while True:
            self.check()
            left=deadline-time.monotonic()
            if left<=0:
                raise subprocess.TimeoutExpired(proc.args,timeout)
            try:
                return proc.wait(timeout=min(INTERVAL,left))
            except subprocess.TimeoutExpired:
                pass

    @contextmanager
    def watch(self):
        self.doc["before"]=snapshot()
        self.observe()
        self.thread.start()
        try:
            self.check()
            yield
        finally:
            self.stopped.set()
            self.thread.join()
            self.doc["after"]=snapshot()
        self.check()


def record_failure(out,scene,tag,identity,registration):
    """Retain bad tickets separately so no failed clock can become a score."""
    folder=out/"tickets"/tag
    r=data(folder/"lease.json")
    m=r["memory"]
    check(PAIR.fullmatch(tag).group(1)==scene and r["ticket"]==tag and
          not r["valid"] and not r["device"] and not r["competitors"] and not r["events"]
          and not r.get("watchdog") and not r.get("diagnostic_error") and r["held"]<570
          and r["registration"]==checksum(registration) and (r.get("observed_command_ms") or 0)<100
          and m["reason"] and reason(tag,m)==m["reason"],"mixed or unproven memory failure")
    rejected=out/"rejected-memory"/scene
    rejected.mkdir(parents=True,exist_ok=True)
    number=2 if (rejected/"1").exists() else 1
    check(not (rejected/str(number)).exists(),"already rejected twice")
    write(folder/"rejection.json",dict(ticket=tag,run=identity,scene=scene,attempt=number,
          reason=m["reason"],lease=digest(folder/"lease.json")))
    folder.rename(rejected/str(number))
    if number==2:
        raise Insufficient("内存不够")
    print("REQUEUE",scene,tag,m["reason"],flush=True)


def rejections(out,scene,identity):
    records=[]
    for attempt in (1,2):
        folder=out/"rejected-memory"/scene/str(attempt)
        if not folder.exists():
            continue
        r=data(folder/"lease.json")
        meta=data(folder/"rejection.json")
        check(meta==dict(ticket=r["ticket"],scene=scene,attempt=attempt,run=identity,
              reason=reason(r["ticket"],r["memory"]),lease=digest(folder/"lease.json"))
              and not r["valid"] and meta["reason"],"changed memory rejection")
        records.append(meta)
    return records


def export_list(out, plan, run):
    # No seconds or quality results in this handoff.
    selected={}
    for job in plan["development"]+plan["holdout"]:
        scene=job["id"]
        path=out/scene/"failure.json"
        if not path.exists():
            continue
        failed=data(path)
        if failed.get("type")!="Insufficient":
            continue
        check(failed["run"]==checksum(run) and failed["job"]==checksum(job)
              and failed["error"]=="内存不够","invalid supplement source")
        rows=rejections(out,scene,checksum(run))
        check(len(rows)==2,"expected exactly two memory rejections")
        selected[scene]=dict(job=checksum(job),rejections=rows)
    if run.get("mode")=="primary":
        payload=dict(revision=run["revision"],source=run["host"],run=checksum(run),jobs=selected)
        write(out/"MEMORY-ONLY.json",dict(payload=payload,checksum=checksum(payload)))
    return selected


def supplement(path,plan,revision,host):
    doc=data(path)
    p=doc["payload"]
    check(checksum(p)==doc["checksum"] and p["revision"]==revision and p["jobs"]
          and "macbook" in p["source"]["model"].lower() and host["model"].lower()=="mac mini"
          and host["machine"]!=p["source"]["machine"],"wrong supplemental run, machine or freeze")
    jobs=[]
    for job in plan["development"]+plan["holdout"]:
        scene=job["id"]
        if scene not in p["jobs"]:
            continue
        row=p["jobs"][scene]
        check(row["job"]==checksum(job) and len(row["rejections"])==2,"job changed or lacks two rejections")
        for count,e in enumerate(row["rejections"],1):
            tag=PAIR.fullmatch(e["ticket"])
            check(tag and tag.group(1)==scene and int(tag.group(2))<job["frames"] and
                  int(tag.group(3)) in job["seeds"] and e["run"]==p["run"] and e["attempt"]==count
                  and e["scene"]==scene and e["reason"] and re.fullmatch("[0-9a-f]{64}",e["lease"]),
                  "unbound supplemental scene")
        jobs.append(job)
    check(len(jobs)==len(p["jobs"]),"unknown supplemental job")
    return jobs
