"""Recognize only a sleeping, launchd-adopted Studio socket worker on this Mac.

Charge the whole measured process for any change in Mach messages, Mach
syscalls, page-ins, threads, state, or excessive CPU time. A new worker can
never join an already running measurement. No status RPC or signal is sent.
"""
import ctypes
from pathlib import Path
import struct
import subprocess
import sys
import time

WORK = Path(__file__).resolve().parents[4]
BLENDER = "/Applications/Blender.app/Contents/MacOS/Blender"
SCRIPT = WORK / ".worktrees/nb-studio/neoblender_bridge/worker.py"
PREFIX = f"{BLENDER} --background --factory-startup --python {SCRIPT} -- --socket "


def sample(pid):
    if sys.platform != "darwin" or not pid.isdecimal():
        return None
    ps = subprocess.run(["ps", "-p", pid, "-o", "ppid=,state=,args="], capture_output=True, text=True)
    fields = ps.stdout.strip().split(None, 2)
    if (ps.returncode or len(fields) != 3 or fields[0] != "1" or not fields[1].startswith("S")
            or not fields[2].startswith(PREFIX) or len(fields[2][len(PREFIX):].split()) != 1):
        return None
    # Darwin PROC_PIDTASKINFO, proc_taskinfo in sys/proc_info.h.
    data = ctypes.create_string_buffer(struct.calcsize("6Q12i"))
    read = ctypes.CDLL("/usr/lib/libproc.dylib").proc_pidinfo
    if read(int(pid), 4, 0, data, len(data)) != len(data):
        return None
    f = struct.unpack("6Q12i", data.raw)
    if f[16]:
        return None
    # Apple silicon Mach timebase in ticks, CPU time is checked in nanoseconds.
    scale = (ctypes.c_uint32 * 2)()
    if ctypes.CDLL(None).mach_timebase_info(ctypes.byref(scale)) != 0 or scale[1] == 0:
        return None
    return (f[8], f[10], f[11], f[12], f[15], (f[2]+f[3])*scale[0]//scale[1], time.monotonic_ns())


def still_idle(before, after):
    if not before or not after or before[:5] != after[:5]:
        return False
    elapsed = after[6] - before[6]
    # The socket's 500 ms accept timeout uses a few microseconds. Allow
    # at most 1 ms CPU per second plus 0.25 ms jitter.
    return elapsed > 0 and 0 <= after[5]-before[5] <= 250_000 + elapsed//1000


class Monitor:
    def __init__(self):
        self.previous = {}

    def screen(self, busy, running=False):
        other, checked = [], {}
        for pid, name in busy:
            if name != "Blender":
                other.append((pid, name))
                continue
            current = sample(pid)
            if pid not in self.previous and not running and current:
                time.sleep(0.65)
                self.previous[pid], current = current, sample(pid)
            if not still_idle(self.previous.get(pid), current):
                other.append((pid, name))
                continue
            if not running:
                print("verified idle Studio worker", pid, current, file=sys.stderr, flush=True)
            checked[pid] = current
        if running:
            other.extend((pid, "Studio worker changed") for pid in self.previous.keys()-checked.keys())
        self.previous = checked
        return other
