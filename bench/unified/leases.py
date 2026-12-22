"""The Studio production queue. Importing this file has no hardware side effects."""
from contextlib import contextmanager
from datetime import datetime
import fcntl
import json
import math
import os
from pathlib import Path
import re
import signal
import shutil
import subprocess as sp
import sys
import tempfile
import time

import oidn_commands
from plan import HUGE, ROOT, check, data, digest, independent, write

sys.path.append(str(HUGE))
from studio_queue import turn

LOCK = Path("/Users/derek/Documents/.gpu-bench.lock")
LIMIT = 570
FAIL = re.compile(r"kIOGPU|InnocentVictim|ImpactingInteractivity|GPU Hang|GPU error/recovery|"
                  r"MTLCommandBufferError|Metal (?:command buffer error|retry)|GPU benchmark failed|"
                  r"CPU fallback|falling back to CPU|device lost|hardware exception|out of GPU memory", re.I)


@contextmanager
def lease(lock):
    queue = lock.parent / ".gpu-queue"
    check(queue.is_dir() and lock.name == ".gpu-bench.lock", "Studio queue missing")
    with turn(lock) as first, tempfile.NamedTemporaryFile(dir=queue, prefix=".unified-") as f:
        f.write(f"{os.getpid()}\n".encode())
        f.flush()
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            if first():
                try:
                    os.link(f.name, lock)
                except FileExistsError:
                    pass
                else:
                    try:
                        if first():
                            yield
                            return
                    finally:
                        check(lock.exists() and os.path.samefile(f.name, lock), "lost GPU lease")
                        lock.unlink()
            time.sleep(.25)


def competitors(child=None):
    table = sp.check_output(["ps", "-ax", "-o", "pid=,ppid=,comm="], text=True)
    tree = {}
    for line in table.splitlines():
        fields = line.split(maxsplit=2)
        if len(fields) == 3:
            pid, parent, cmd = fields
            tree[int(pid)] = (int(parent), Path(cmd).name)
    owned = {child, os.getpid()}
    for _ in range(10):
        more = {p for p,(pp,_) in tree.items() if pp in owned} - owned
        if not more:
            break
        owned |= more
    names = {"blender","neoblender","gpu_bench","instanced","production","cycles","volume_frames",
             "physics_probe","cargo","rustc","hbprobe","ffmpeg","volume_ir"}
    return [(p,n) for p,(_,n) in tree.items() if p not in owned and n.lower() in names]


def device_messages(start, end):
    wall = lambda x: datetime.fromtimestamp(x).strftime("%Y-%m-%d %H:%M:%S")
    pred = 'process != "log" AND (' + ' OR '.join('eventMessage CONTAINS[c] "'+w+'"' for w in
           ["kIOGPU","GPU error/recovery","ImpactingInteractivity","GPU Hang","MTLCommandBufferError"]) + ')'
    log = sp.check_output(["/usr/bin/log","show","--style","compact","--start",wall(start),
                           "--end",wall(end+1),"--predicate",pred], text=True, timeout=25)
    return [line[:650] for line in log.splitlines() if FAIL.search(line)][:12]


def observed_peak(folder):
    """Include complete Metal events from interrupted tickets. Never use them to award a score."""
    values=[]
    def record(r):
        ms=r.get("max_ms") if isinstance(r,dict) else None
        if type(ms) in (float,int) and math.isfinite(ms) and ms>0:
            values.append(ms)
    if (folder/"native.log").is_file():
        with (folder/"native.log").open(errors="replace") as log:
            for line in log:
                if line.startswith("NB_METAL_COMMANDS "):
                    try:
                        record(json.loads(line.split(" ",1)[1]))
                    except ValueError:
                        continue  # Interrupted frame. No substitution for the missing command.
    if (folder/"post.json").is_file():
        try:
            post=data(folder/"post.json")
            for tr in (post.get("layer_traces") or {"Combined":post.get("trace")}).values():
                if isinstance(tr,dict):
                    record(tr.get("metal_commands"))
        except (ValueError,AttributeError):
            pass
    return max(values,default=None)


def budget(output,scene):
    """Diagnostic inventory including refusals and timeouts. Exclude imported reference tickets."""
    held=[]
    oidn=[]
    commands=[]
    issues=[]
    for path in sorted((output/"tickets").glob(scene+"-[0-9][0-9][0-9]-*/lease.json")):
        # Reference receipts copied from the durable cache belong to a
        # previous job. Do not attribute their held time to the timed run.
        suffix=path.parent.name[len(scene)+1:]
        if suffix[4:].startswith(("ref","view")) and (output/scene/suffix[:3]/"v2.json").is_file():
            continue
        rec=data(path)
        if "limit_s" not in rec:
            continue
        label=path.parent.name
        if observed := oidn_commands.collect(path.parent, rec):
            oidn.append(observed)
        seconds=rec.get("held")
        if seconds is not None:
            held.append((seconds,label))
            if seconds>=LIMIT:
                issues.append(dict(ticket=label,reason="lease limit",seconds=seconds))
        if rec.get("watchdog"):
            issues.append(dict(ticket=label,reason="lease watchdog",worker=rec["watchdog"]))
        peak=rec.get("observed_command_ms")
        if peak is not None:
            commands.append((peak,label))
            if peak>=100:
                issues.append(dict(ticket=label,reason="Metal command >= 100 ms",ms=peak))
    seconds,lease_name=max(held,default=(None,None))
    ms,command_name=max(commands,default=(None,None))
    return dict(held_s=seconds,lease_ticket=lease_name,metal_ms=ms,metal_ticket=command_name,
                leases=len(held),oidn=oidn_commands.summarize(oidn,issues),violations=issues)


class Ticket:
    def __init__(self, directory, label):
        self.path = directory
        self.meta = dict(ticket=label, pid=os.getpid(), limit_s=LIMIT, queued=time.time(), commands=[], valid=False,
                         device=False, competitors=[])

    def call(self, tag, args, env):
        independent(env)
        if time.monotonic() >= self.stop:
            self.meta["watchdog"]=tag
            raise TimeoutError(f"{LIMIT}s Studio lease budget before {tag}")
        log = self.path / (tag + ".log")
        cmd = list(map(str, args))
        row = {"argv": cmd, "log":log.name, "start":time.time(),
               "flags":{k:v for k,v in env.items() if k.startswith(("NB_","HB_")) or k=="SEED"}}
        self.meta["commands"].append(row)
        with log.open("xb") as f:
            proc = sp.Popen(cmd, stdout=f, stderr=sp.STDOUT, start_new_session=True, cwd=ROOT, env=env)
            row["pid"] = proc.pid
            try:
                while proc.poll() is None:
                    remaining = self.stop-time.monotonic()
                    if remaining <= 0:
                        self.meta.update(device=True,watchdog=tag)
                        raise TimeoutError(f"{LIMIT}s Studio lease budget during {tag}")
                    try:
                        proc.wait(timeout=min(.75,remaining))
                    except sp.TimeoutExpired:
                        self.meta["competitors"] += competitors(proc.pid)
            finally:
                if proc.poll() is None:
                    try:
                        os.killpg(proc.pid,signal.SIGTERM)
                        proc.wait(timeout=2)
                    except sp.TimeoutExpired:
                        os.killpg(proc.pid,signal.SIGKILL)
                        proc.wait()
                    except ProcessLookupError:
                        proc.wait()
                row.update(end=time.time(), rc=proc.returncode)
        logtext = log.read_text(errors="replace")
        if FAIL.search(logtext):
            self.meta["device"] = True
            raise RuntimeError("GPU error, retry or fallback in "+log.name)
        check(proc.returncode == 0, "worker failed "+log.name)
        check(not self.meta["competitors"], "external render, encode or compilation in lease")
        return logtext


class StopDevice(RuntimeError):
    pass


class Queue:
    def __init__(self, output, minimum=0):
        self.minimum=minimum
        self.dir = output / "tickets"
        self.dir.mkdir(exist_ok=True)
        self.streak = 0
        self.lock = LOCK

    def check_space(self):
        if self.minimum:
            check(shutil.disk_usage(self.dir).free>=self.minimum,"insufficient scratch space before Studio ticket")

    @contextmanager
    def take(self, name):
        self.check_space()
        path = self.dir / name
        path.mkdir()
        t = Ticket(path, name)
        rec = t.meta
        print("FIFO",name,flush=True)
        try:
            with lease(self.lock):
                self.check_space()
                rec["take"] = time.time()
                begin = time.monotonic()
                t.stop = begin + LIMIT - 6
                try:
                    rec["competitors"] = competitors()
                    check(not rec["competitors"],"busy before first command")
                    yield t
                    rec["competitors"] += competitors()
                    check(rec["commands"] and not rec["competitors"],"empty or contested ticket")
                    check(time.monotonic()-begin < LIMIT,"lease overrun")
                    rec["valid"] = True
                finally:
                    rec["held"] = time.monotonic() - begin
                    rec["end"] = time.time()
        except BaseException as e:
            rec.update(valid=False,error=str(e))
            raise
        finally:
            if "end" in rec:
                try:
                    rec["observed_command_ms"] = observed_peak(path)
                    rec["events"] = device_messages(rec["take"],rec["end"])
                    rec["device"] |= bool(rec["events"])
                except Exception as e:
                    rec.update(valid=False,diagnostic_error=str(e))
                if rec["device"]:
                    rec["valid"] = False
                    self.streak += 1
                elif rec["valid"]:
                    self.streak = 0
            rec["device_streak"] = self.streak
            rec["files"] = {p.name:digest(p) for p in path.iterdir()
                            if p.is_file() and p.suffix in (".json",".log")}
            write(path / "lease.json", rec)
            if self.streak >= 2 or "diagnostic_error" in rec:
                raise StopDevice(f"Stop all GPU work, see {path}/lease.json")
        check(rec["valid"], "unusable Studio ticket "+name)
