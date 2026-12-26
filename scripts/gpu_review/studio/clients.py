"""Passive Apple GPU client snapshots. No device, render, queue or process control.

Use a private log outside the lease evidence directory. Start before launching
the worker. Its PID can be supplied later to attributed() from the lease log.
All timestamps without a documented domain remain raw driver counters.
"""
from collections import Counter
import ctypes
import json
import os
from pathlib import Path
import plistlib
import re
import subprocess
import sys
import threading
import time


IOREG = ("/usr/sbin/ioreg", "-a", "-r", "-l", "-c", "AGXAccelerator")
# Never request args, command lines, user names, environment or working directories.
PS = ("/bin/ps", "-ax", "-o", "pid=,ppid=,comm=")


def _timebase():
    if sys.platform != "darwin":
        return None
    lib = ctypes.CDLL(None)
    scale = (ctypes.c_uint32 * 2)()
    if lib.mach_timebase_info(ctypes.byref(scale)) or not all(scale):
        return None
    lib.mach_absolute_time.restype = ctypes.c_uint64
    return lib.mach_absolute_time, scale[0], scale[1]


MACH = _timebase()


def stamp():
    start = time.monotonic_ns()
    values = dict(monotonic_ns=start, perf_counter_ns=time.perf_counter_ns(), time_ns=time.time_ns())
    if MACH:
        ticks = MACH[0]()
        values.update(mach_ticks=ticks, uptime_ns=ticks * MACH[1] // MACH[2])
    for key, clock in (("uptime_ns", "CLOCK_UPTIME_RAW"), ("monotonic_raw_ns", "CLOCK_MONOTONIC_RAW")):
        if hasattr(time, clock):
            values[key] = time.clock_gettime_ns(getattr(time, clock))
    values["span_ns"] = time.monotonic_ns() - start
    return values


def short_name(value):
    # IOUserClientCreator is "pid N, process". ps comm may be an absolute
    # executable path with spaces. Keep only the executable leaf.
    value = re.split(r"\s+(?=-|/|\w+=)", value.strip(), maxsplit=1)[0]
    leaf = os.path.basename(value)
    return leaf if re.fullmatch(r"[\w .+()@-]{1,96}", leaf) else None


def group(name):
    lower = (name or "").lower()
    for label, names in (("ffmpeg", ("ffmpeg",)), ("chrome", ("chrome", "chromium")),
                         ("swift", ("swift",)), ("desktop", ("desktop", "windowserver", "finder", "dock")),
                         ("render", ("blender", "gpu_bench", "instanced", "production", "cycles"))):
        if any(word in lower for word in names):
            return label
    return None


def processes(raw):
    table = {}
    for row in raw.decode(errors="replace").splitlines():
        fields = row.split(None, 2)
        if len(fields) == 3 and fields[0].isdigit() and fields[1].isdigit():
            name = short_name(fields[2])
            table[int(fields[0])] = dict(pid=int(fields[0]), ppid=int(fields[1]), name=name, group=group(name))
    return table


def owner(pid, table, monitor, worker):
    """Worker membership takes precedence over being a child of the monitor."""
    seen = set()
    while pid and pid not in seen:
        if pid == worker:
            return "worker"
        if pid == monitor:
            return "self" if not seen else "own"
        if pid == 1:
            return "other"
        if pid not in table:
            return "unknown"
        seen.add(pid)
        pid = table[pid]["ppid"]
    return "unknown"


def identify(row, worker):
    table = {p["pid"]: p for p in row["processes"]}
    for item in row["processes"] + row["clients"]:
        item["owner"] = owner(item["pid"], table, row["pid"], worker)
    row["worker_pid"] = worker
    return row


def attributed(path, worker_pid):
    """Yield snapshots with the worker subtree relabelled, without rewriting the log."""
    with Path(path).open() as f:
        for line in f:
            row = json.loads(line)
            if row["kind"] == "sample":
                yield identify(row, worker_pid)


def counter(raw):
    return raw if type(raw) is int and raw >= 0 else None


def clients(driver):
    for client in driver.get("IORegistryEntryChildren", []):
        creator = re.fullmatch(r"pid\s+([0-9]+),\s*(.*)", client.get("IOUserClientCreator", ""))
        entries = client.get("AppUsage", [])
        if isinstance(entries, dict):
            entries = [entries]
        for app in entries:
            yield dict(client_id=counter(client.get("IORegistryEntryID")),
                       pid=int(creator[1]) if creator else None,
                       creator=short_name(creator[2]) if creator else None,
                       api=short_name(app.get("API", "")),
                       accumulatedGPUTime=counter(app.get("accumulatedGPUTime")),
                       lastSubmittedTime=counter(app.get("lastSubmittedTime")))


def _key(item):
    return item["client_id"], item["pid"], item["api"]


def changes(row, previous):
    # Never treat the lifetime total of a new, reset or ambiguous client as
    # activity during this ticket. A changed submission is not a completion.
    now = Counter(map(_key, row["clients"]))
    prior = previous["clients"] if previous else []
    old = Counter(map(_key, prior))
    by_key = {_key(item): item for item in prior}
    for item in row["clients"]:
        key = _key(item)
        item.update(delta_gpu_raw=None, submitted=None)
        if not key[0] or now[key] != 1 or old[key] > 1:
            item["state"] = "ambiguous"
        elif not old[key] or previous["registry"] != row["registry"]:
            item["state"] = "new"
        else:
            earlier = by_key[key]
            a, b = (x["accumulatedGPUTime"] for x in (earlier, item))
            c, d = (x["lastSubmittedTime"] for x in (earlier, item))
            if None in (a, b, c, d):
                item["state"] = "missing"
            elif b < a or d < c:
                item["state"] = "reset"
            else:
                item.update(state="matched", delta_gpu_raw=b-a, submitted=d > c)
                if d > c:
                    # Only hypotheses. Keep raw values for independent clock checks.
                    item["submission_clocks"] = [
                        clock for clock in ("uptime_ns", "monotonic_raw_ns", "mach_ticks", "time_ns")
                        if clock in row["end"] and previous["begin"][clock] <= d <= row["end"][clock]]


def _read(args):
    return subprocess.check_output(args, stderr=subprocess.DEVNULL, timeout=2)


def snapshot(pid, worker, previous):
    begin = stamp()
    raw = _read(IOREG)
    end = stamp()
    ps = _read(PS)
    ps_end = stamp()
    driver, = plistlib.loads(raw)
    entries = list(clients(driver))
    if not entries:
        raise ValueError("no AGX client counters")
    table = processes(ps)
    keep = {p["pid"] for p in table.values() if p["group"]} | {pid, worker}
    keep.update(item["pid"] for item in entries)
    for start in tuple(keep):
        while start in table and table[start]["ppid"] not in keep:
            start = table[start]["ppid"]
            keep.add(start)
    row = dict(kind="sample", pid=pid, begin=begin, end=end, ps_end=ps_end,
               registry=counter(driver.get("IORegistryEntryID")),
               utilization=counter(driver.get("PerformanceStatistics", {}).get("Device Utilization %")),
               clients=entries, processes=[p for k, p in table.items() if k in keep])
    changes(row, previous)
    return identify(row, worker)


class Monitor:
    """One exclusive JSONL log. A failed baseline stops before worker launch."""
    def __init__(self, path, interval=0.15, worker_pid=None):
        if not 0.1 <= interval <= 0.2:
            raise ValueError("expected a 100 to 200 ms polling interval")
        self.path, self.interval = Path(path), interval
        self.pid, self.worker_pid = os.getpid(), worker_pid
        self._event, self._lock = threading.Event(), threading.Lock()
        self._file = self._previous = self._thread = None
        self.samples = self.gaps = 0

    def _write(self, row):
        with self._lock:
            self._file.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
            self._file.flush()

    def _poll(self, required=False):
        try:
            row = snapshot(self.pid, self.worker_pid, self._previous)
        except Exception as exc:
            self.gaps += 1
            self._previous = None
            self._write(dict(kind="gap", clock=stamp(), error=type(exc).__name__))
            if required:
                raise RuntimeError("no passive AGX baseline") from None
            return
        self._write(row)
        self._previous = row
        self.samples += 1

    def _loop(self):
        wait = self.interval
        while not self._event.wait(wait):
            start = time.monotonic()
            self._poll()
            remaining = self.interval - (time.monotonic() - start)
            wait = remaining if remaining > 0 else self.interval

    def start(self):
        if self._file is not None:
            raise RuntimeError("monitor is single use")
        self._file = self.path.open("x", encoding="utf-8")
        try:
            self._write(dict(kind="start", clock=stamp(), pid=self.pid, worker_pid=self.worker_pid,
                             interval_s=self.interval, mach_timebase=list(MACH[1:]) if MACH else None))
            self._poll(required=True)
            self._thread = threading.Thread(target=self._loop, name="AGX counters", daemon=True)
            self._thread.start()
        except BaseException:
            self._file.close()
            raise
        return self

    def worker(self, pid):
        if type(pid) is not int or pid <= 1 or pid == self.pid:
            raise ValueError("invalid worker PID")
        self.worker_pid = pid
        self._write(dict(kind="worker", clock=stamp(), worker_pid=pid))

    def mark(self, label):
        if not re.fullmatch(r"[A-Za-z0-9_.:-]{1,64}", label):
            raise ValueError("use a short identifier")
        self._write(dict(kind="mark", clock=stamp(), label=label))

    def stop(self):
        if not self._file or self._file.closed:
            return
        self._event.set()
        self._thread.join()
        try:
            self._poll()
            self._write(dict(kind="stop", clock=stamp(), samples=self.samples, gaps=self.gaps))
        finally:
            self._file.close()

    __enter__ = start

    def __exit__(self, *_):
        self.stop()
